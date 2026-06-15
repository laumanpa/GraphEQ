#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gnn_detector.py
===============

Graph-neuronales Netz fuer die Mehrstations-Detektion und -Klassifikation
seismischer Events (NOISE / VT / LF / DLF / HYBRID) aus den synthetischen
Trainingsdaten von dlf_lf_waveform_generator.py + generate_noise.py.

Kernidee
--------
Jedes Zeitfenster ist ein Graph:
  * Knoten   = Stationen, Knoten-Input = 3-Komponenten-Wellenform (Z,N,E)
  * Kanten   = Stationspaare (voll verbunden bei <=~12 Knoten)
  * Kanten-  = relative Geometrie: Interstations-Distanz (normiert) + Azimut
    merkmale   als (sin, cos)  -> KEINE Quell-Distanz (waere Label-Leakage)

Damit lernt das Netz stationsuebergreifende Kohaerenz (das, was A6-DFMSD von
Hand ausnutzt) - der entscheidende Unterschied zum Einzelstations-Picker.

Koepfe
------
  1) graph-level Klassifikation (5 Klassen). Detektion = 1 - P(NOISE).
  2) (optional, --aux-weight>0) knoten-level P-Onset-Regression (normiert),
     maskiert auf Stationen mit gueltiger P-Zeit im Fenster.

Reines PyTorch + NumPy (kein torch_geometric). Graph-Batching ueber einen
batch-Indexvektor; Aggregation ueber index_add_ / scatter_reduce_.

Aufruf
------
  python gnn_detector.py --dataset-dir ./synthetic_dataset \
      --epochs 30 --batch-size 16 --device cpu --out model.pt
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import math
import os
from dataclasses import dataclass
from typing import List, Dict, Optional

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from rich.console import Console
    from rich.progress import (
        Progress, BarColumn, TextColumn, TimeElapsedColumn,
        TimeRemainingColumn, MofNCompleteColumn, SpinnerColumn,
        TaskProgressColumn,
    )
    from rich.table import Table
    from rich.panel import Panel
    from rich.text import Text
    _RICH = True
    console = Console()
except ImportError:
    _RICH = False
    console = None  # type: ignore

R_EARTH = 6371000.0
CLASSES = ["NOISE", "VT", "LF", "DLF", "HYBRID"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


# ==========================================================================
# 1) Graph-Bau: ein Event-.npz + Katalogeintrag -> Graph-Tensoren
# ==========================================================================
def geodesic_dist_az(lat1, lon1, lat2, lon2):
    """Distanz [m] und Azimut [rad] von Punkt 1 nach Punkt 2 (haversine)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    dist = 2 * R_EARTH * math.asin(min(1.0, math.sqrt(a)))
    y = math.sin(dlmb) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dlmb)
    az = math.atan2(y, x)
    return dist, az


# --------------------------------------------------------------------------
# Kohaerenz-Features fuer Kanten (Kovarianz-Graph, Operator-Framework Def. 5.1)
# --------------------------------------------------------------------------
N_COHERENCE_FEATS = 4   # [maxcc_z, lag_norm, coh_lf, coh_hf]


def _bandpass_simple(x: np.ndarray, dt: float, flo: float, fhi: float,
                     order: int = 4) -> np.ndarray:
    """Butterworth-Bandpass via scipy (nur fuer Edge-Feature-Berechnung)."""
    from scipy.signal import butter, lfilter
    nyq = 0.5 / dt
    flo = max(flo, 1e-3); fhi = min(fhi, 0.95 * nyq)
    if flo >= fhi:
        return x.astype(np.float32)
    b, a = butter(order, [flo / nyq, fhi / nyq], btype="band")
    return lfilter(b, a, x).astype(np.float32)


def coherence_features(arr_i: np.ndarray, arr_j: np.ndarray, dt: float,
                       max_lag_s: float = 8.0,
                       bands_hz=((0.5, 3.0), (3.0, 10.0))) -> List[float]:
    """Inter-Stations-Kohaerenz-Features fuer ein Stationspaar (i, j).

    Operator-Framework (Def. 5.1) trennt den geometrischen Graphen vom
    Kovarianz-/Kohaerenz-Graphen. Die Kohaerenz ist die Information, die
    A6-DFMSD von Hand ausnutzt -- ohne sie fehlt dem GNN die wichtigste
    stationsuebergreifende Evidenz fuer schwache, emergente LF-Signale.

    Eingabe: arr_i, arr_j sind (3, T)-Arrays nach Per-Knoten-Normierung.
    Ausgabe (Liste von 4 floats):
        [maxcc_z, lag_norm, coh_lf, coh_hf]
      maxcc_z  : max normalisierte |Kreuzkorrelation| auf Z in [0, 1]
      lag_norm : Lag des Max in [-1, 1] (skaliert mit max_lag_s)
      coh_lf   : maxcc auf Z im 0.5-3 Hz-Band
      coh_hf   : maxcc auf Z im 3-10 Hz-Band

    Nur Z-Komponente: horizontale Kohaerenz ist orientierungs-abhaengig
    und damit empfindlicher gegen StationXML-Fehler. Werte sind durch
    np.clip in [-1,1] bzw. [0,1] beschraenkt -- keine Numerik-Ausreisser.
    """
    z_i = arr_i[0].astype(np.float32)
    z_j = arr_j[0].astype(np.float32)
    T_ = z_i.size

    def _l2(x):
        n = float(np.sqrt(np.dot(x, x)))
        return x / n if n > 1e-12 else x

    z_i_n = _l2(z_i)
    z_j_n = _l2(z_j)

    max_lag = int(min(max_lag_s / dt, T_ // 2 - 1))
    if max_lag <= 0:
        return [0.0] * N_COHERENCE_FEATS

    cc = np.correlate(z_i_n, z_j_n, mode="full")
    center = T_ - 1
    cc = cc[center - max_lag: center + max_lag + 1]
    idx = int(np.argmax(np.abs(cc)))
    maxcc_z = float(np.clip(np.abs(cc[idx]), 0.0, 1.0))
    lag = idx - max_lag
    lag_norm = float(np.clip(lag / max_lag, -1.0, 1.0))

    band_feats = []
    for flo, fhi in bands_hz:
        zi_b = _l2(_bandpass_simple(z_i, dt, flo, fhi))
        zj_b = _l2(_bandpass_simple(z_j, dt, flo, fhi))
        cc_b = np.correlate(zi_b, zj_b, mode="full")
        cc_b = cc_b[center - max_lag: center + max_lag + 1]
        band_feats.append(float(np.clip(np.abs(cc_b).max(), 0.0, 1.0)))

    return [maxcc_z, lag_norm] + band_feats


def group_by_station(data: np.ndarray, codes: List[str], comps=("Z", "N", "E")):
    """(n_channels,T) + codes -> {sta: (3,T) in Reihenfolge comps}."""
    by_sta: Dict[str, Dict[str, np.ndarray]] = {}
    for row, code in zip(data, codes):
        parts = code.split(".")
        sta, comp = parts[1], parts[-1]
        by_sta.setdefault(sta, {})[comp] = row
    out = {}
    T = data.shape[1]
    for sta, d in by_sta.items():
        chans = [d.get(c, np.zeros(T, dtype=np.float32)) for c in comps]
        out[sta] = np.stack(chans, axis=0).astype(np.float32)
    return out


def fix_length(x: np.ndarray, T: int) -> np.ndarray:
    """(C, t) auf feste Laenge T bringen (zero-pad rechts oder croppen)."""
    c, t = x.shape
    if t == T:
        return x
    if t > T:
        return x[:, :T]
    out = np.zeros((c, T), dtype=x.dtype)
    out[:, :t] = x
    return out


def normalize_node(x: np.ndarray, return_sigma: bool = False):
    """Robuste Per-Knoten-Normierung fuer Echtdaten.

    Probleme mit x.std() auf echten Traces:
      - Clips/Glitches blaehen die Std auf -> Unternormierung des Signals.
      - Luecken (konstante Fill-Abschnitte) -> Std ~ 0 -> Division explodiert.
      - Kulturelle Transienten -> Std von einem Spike getrieben.

    Loesung: MAD (Median Absolute Deviation) als robuster Schaetzer
    (sigma_hat = MAD/0.6745 ist konsistent mit Std fuer Normalverteilung).
    Zusaetzlich hard-clip auf +-10 sigma: Glitches werden begrenzt, aber
    seismische Amplituden (typisch < 8 sigma nach Filterung) unveraendert.

    Wenn return_sigma=True, wird zusaetzlich der robuste sigma-Wert vor der
    Normierung zurueckgegeben. Dieser Skalar traegt die Information, die
    durch die per-Knoten-Normierung sonst verloren ginge -- entscheidend
    fuer die Magnituden-Schaetzung, die *gerade* von der Amplitude lebt.
    """
    x = np.where(np.isfinite(x), x, 0.0).astype(np.float32)
    mad = float(np.median(np.abs(x - np.median(x))))
    sigma = max(mad / 0.6745, 1e-6)
    out = np.clip(x / sigma, -10.0, 10.0).astype(np.float32)
    if return_sigma:
        return out, sigma
    return out


@dataclass
class Graph:
    x: torch.Tensor            # (N, 3, T)
    edge_index: torch.Tensor   # (2, E) long
    edge_attr: torch.Tensor    # (E, edge_dim) float
    y: int                     # Klassenindex
    node_p: torch.Tensor       # (N,) normierte P-Onset-Position oder NaN
    node_mask: torch.Tensor    # (N,) bool: gueltige P im Fenster
    # NEU: Magnituden-Erweiterung
    node_amp: torch.Tensor     # (N, 2) log10(sigma) und log10(dist_m + eps)
    mag: float                 # Event-Magnitude (NaN bei NOISE)
    mag_valid: bool            # False bei NOISE oder fehlendem Label


def build_graph(npz_path: str, label: dict, T: int,
                use_coherence: bool = False) -> Optional[Graph]:
    z = np.load(npz_path, allow_pickle=True)
    data = z["data"].astype(np.float32)
    codes = [str(c) for c in z["channel_codes"]]
    dt = float(z["dt"])

    by_sta = group_by_station(data, codes)
    stations_meta = {s["sta"]: s for s in label.get("stations", [])}
    stas = [s for s in by_sta.keys() if s in stations_meta]
    if len(stas) < 2:
        return None
    # Knoten-Permutation: zufaellige Reihenfolge statt sortierter Stationsnamen.
    # Wichtig, damit das Netz keine implizite Stationsidentitaet ueber die
    # Knotenposition lernt -- in Synthetik waeren Stationen 'S00..Snn'
    # alphabetisch, im Generator zufaellig platziert; in Echtdaten sind die
    # Namen anders, die Sortierreihenfolge waere aber konstant pro Inferenz.
    rng_local = np.random.default_rng(
        abs(hash(label.get("event_id", ""))) % (2**32))
    rng_local.shuffle(stas)

    # Knoten-Features (Wellenform). Wir speichern auch die nicht-normierte
    # Variante zwischen, falls wir Kohaerenz-Features berechnen -- die
    # arbeiten mit L2-Normierung pro Paar, sind also unabhaengig von der
    # globalen Per-Knoten-Std-Normierung, aber wir brauchen die Roh-Arrays.
    # Zusaetzlich: pro Knoten das robuste sigma erhalten -- das ist die
    # physikalische Amplitude, die durch die Normierung sonst weggewaschen
    # wird. Wird als Seitenkanal fuer den Magnituden-Kopf gebraucht.
    xs_norm, xs_raw, sigmas = [], [], []
    for s in stas:
        xn = fix_length(by_sta[s], T)
        xs_raw.append(xn.astype(np.float32))
        x_n, sig = normalize_node(xn, return_sigma=True)
        xs_norm.append(x_n)
        sigmas.append(sig)
    x = torch.from_numpy(np.stack(xs_norm, axis=0)).float()   # (N,3,T)

    # Kanten: voll verbunden ohne Self-Loops. Geometrie-Features (3) plus
    # optional Kohaerenz-Features (4) -- siehe Operator-Framework Def. 5.1.
    coords = [(stations_meta[s]["lat"], stations_meta[s]["lon"]) for s in stas]
    src, dst, eattr = [], [], []
    dist_scale = 50000.0
    for i in range(len(stas)):
        for j in range(len(stas)):
            if i == j:
                continue
            d, az = geodesic_dist_az(coords[i][0], coords[i][1],
                                     coords[j][0], coords[j][1])
            feats = [d / dist_scale, math.sin(az), math.cos(az)]
            if use_coherence:
                feats += coherence_features(xs_raw[i], xs_raw[j], dt)
            src.append(i)
            dst.append(j)
            eattr.append(feats)
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.tensor(eattr, dtype=torch.float)

    # Klassenlabel
    y = CLASS_TO_IDX.get(label.get("event_class", "NOISE"), 0)

    # Knoten-P-Onset (normiert auf [0,1] im Fenster), maskiert
    node_p = torch.full((len(stas),), float("nan"))
    node_mask = torch.zeros(len(stas), dtype=torch.bool)
    t_start = label.get("t_start_rel_source_s", None)
    phases = label.get("phases_rel_source_s", {}) or {}
    if t_start is not None:
        for k, s in enumerate(stas):
            tp = phases.get(s, {}).get("tP", None)
            if tp is None:
                continue
            frac = (tp - t_start) / (T * dt)
            if 0.0 <= frac <= 1.0:
                node_p[k] = frac
                node_mask[k] = True

    # NEU: Magnituden-Seitenkanal pro Knoten = (log10(sigma), log10(dist+eps)).
    # log10 weil Amplitude und Distanz multi-skalig sind und Magnitude
    # ohnehin logarithmisch definiert ist. dist_m kann beim NOISE fehlen
    # oder bei Echtdaten -- wir fuellen dann mit dem Median ueber valide
    # Stationen oder Standard-50km bei voellig fehlender Info.
    dists = []
    for s in stas:
        d = phases.get(s, {}).get("dist_m", None)
        if d is None:
            d = stations_meta.get(s, {}).get("dist_m", None)
        dists.append(float(d) if d is not None else None)
    if any(d is not None for d in dists):
        med = float(np.median([d for d in dists if d is not None]))
    else:
        med = 50000.0
    dists_filled = [d if d is not None else med for d in dists]
    node_amp = torch.zeros((len(stas), 2), dtype=torch.float32)
    for k in range(len(stas)):
        node_amp[k, 0] = float(np.log10(max(sigmas[k], 1e-12)))
        node_amp[k, 1] = float(np.log10(max(dists_filled[k], 1.0)))

    # Magnituden-Label: bei NOISE/fehlend NaN + Maske=False
    mag_raw = label.get("magnitude", None)
    mag_valid = (mag_raw is not None) and (label.get("event_class") != "NOISE")
    mag_val = float(mag_raw) if mag_valid else float("nan")

    return Graph(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y,
                 node_p=node_p, node_mask=node_mask,
                 node_amp=node_amp, mag=mag_val, mag_valid=mag_valid)


# ==========================================================================
# 2) Dataset + Batching
# ==========================================================================
class SeismoGraphDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_dir: str, T: Optional[int] = None,
                 use_coherence: bool = False):
        self.dir = dataset_dir
        self.use_coherence = use_coherence
        # Katalog einlesen (event_id -> label)
        self.catalog: Dict[str, dict] = {}
        cat_path = os.path.join(dataset_dir, "catalog.jsonl")
        if not os.path.exists(cat_path):
            raise SystemExit(f"catalog.jsonl fehlt in {dataset_dir}")
        with open(cat_path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                lab = json.loads(line)
                self.catalog[lab["event_id"]] = lab

        # .npz auflisten
        self.paths = sorted(glob.glob(os.path.join(dataset_dir, "event_*.npz")))
        if not self.paths:
            raise SystemExit(f"Keine event_*.npz in {dataset_dir}")

        # feste Fensterlaenge T bestimmen
        if T is None:
            if _RICH:
                with console.status("[cyan]Bestimme Fensterlaenge (T) aus Daten..."):
                    T = self._infer_T()
            else:
                print("[data] Bestimme Fensterlaenge T ...")
                T = self._infer_T()
        self.T = T
        if _RICH:
            console.print(f"[green]Fensterlaenge:[/green] T={self.T} Samples")

        # Graphen vorbauen (Datensaetze sind klein genug fuers RAM-Caching)
        self.graphs: List[Graph] = []
        skipped = 0
        if _RICH:
            prog = Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TextColumn("[cyan]{task.fields[ok]} ok"),
                TextColumn("[red]{task.fields[skip]} skip"),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=console,
            )
            with prog:
                task = prog.add_task(
                    "[bold cyan]Baue Graphen...",
                    total=len(self.paths), ok=0, skip=0,
                )
                for p in self.paths:
                    eid = self._eid_from_path(p)
                    lab = self.catalog.get(eid)
                    if lab is None:
                        skipped += 1
                    else:
                        g = build_graph(p, lab, self.T,
                                        use_coherence=self.use_coherence)
                        if g is None:
                            skipped += 1
                        else:
                            self.graphs.append(g)
                    prog.update(task, advance=1,
                                ok=len(self.graphs), skip=skipped)
        else:
            for p in self.paths:
                eid = self._eid_from_path(p)
                lab = self.catalog.get(eid)
                if lab is None:
                    skipped += 1
                    continue
                g = build_graph(p, lab, self.T, use_coherence=self.use_coherence)
                if g is None:
                    skipped += 1
                    continue
                self.graphs.append(g)

        if not self.graphs:
            raise SystemExit("Keine gueltigen Graphen gebaut.")

        counts = np.bincount([g.y for g in self.graphs], minlength=len(CLASSES))
        if _RICH:
            console.print(
                f"[bold green]{len(self.graphs)}[/bold green] Graphen geladen "
                f"(T={self.T}), [red]{skipped}[/red] uebersprungen."
            )
            tbl = Table(title="Klassenverteilung", show_header=True,
                        header_style="bold magenta")
            tbl.add_column("Klasse", style="cyan")
            tbl.add_column("Anzahl", justify="right")
            tbl.add_column("Anteil", justify="right")
            total = len(self.graphs)
            for i, cls in enumerate(CLASSES):
                n = int(counts[i])
                tbl.add_row(cls, str(n), f"{n/total:.1%}")
            console.print(tbl)
        else:
            print(f"[data] {len(self.graphs)} Graphen geladen (T={self.T}), "
                  f"{skipped} uebersprungen.")
            print("[data] Klassen:",
                  {CLASSES[i]: int(counts[i]) for i in range(len(CLASSES))})

    @staticmethod
    def _eid_from_path(p: str) -> str:
        base = os.path.basename(p)[len("event_"):-len(".npz")]
        return base

    def _infer_T(self) -> int:
        cfg_path = os.path.join(self.dir, "gen_config.json")
        ns = []
        # erst gen_config (window_s / dt), sonst Median der n_samples
        for p in self.paths[:200]:
            z = np.load(p, allow_pickle=True)
            ns.append(int(z["data"].shape[1]))
        if os.path.exists(cfg_path):
            with open(cfg_path) as fh:
                cfg = json.load(fh).get("config", {})
            window_s = cfg.get("window_s", None)
            if window_s and ns:
                # dt aus erstem Event
                dt = float(np.load(self.paths[0], allow_pickle=True)["dt"])
                return int(round(window_s / dt))
        return int(np.median(ns)) if ns else 3600

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]


def collate_graphs(batch: List[Graph]):
    """Block-diagonales Batching mit batch-Indexvektor (PyG-Muster)."""
    xs, edge_indices, edge_attrs = [], [], []
    ys, node_ps, node_masks, batch_idx = [], [], [], []
    node_amps, mags, mag_masks = [], [], []
    node_offset = 0
    for gi, g in enumerate(batch):
        n = g.x.size(0)
        xs.append(g.x)
        edge_indices.append(g.edge_index + node_offset)
        edge_attrs.append(g.edge_attr)
        ys.append(g.y)
        node_ps.append(g.node_p)
        node_masks.append(g.node_mask)
        node_amps.append(g.node_amp)
        mags.append(g.mag if g.mag_valid else 0.0)
        mag_masks.append(bool(g.mag_valid))
        batch_idx.append(torch.full((n,), gi, dtype=torch.long))
        node_offset += n
    return {
        "x": torch.cat(xs, 0),
        "edge_index": torch.cat(edge_indices, 1),
        "edge_attr": torch.cat(edge_attrs, 0),
        "y": torch.tensor(ys, dtype=torch.long),
        "node_p": torch.cat(node_ps, 0),
        "node_mask": torch.cat(node_masks, 0),
        "node_amp": torch.cat(node_amps, 0),       # (N_total, 2)
        "mag": torch.tensor(mags, dtype=torch.float32),
        "mag_mask": torch.tensor(mag_masks, dtype=torch.bool),
        "batch": torch.cat(batch_idx, 0),
        "num_graphs": len(batch),
    }


# ==========================================================================
# 3) Aggregations-Helfer (scatter)
# ==========================================================================
def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int):
    out = src.new_zeros((dim_size, src.size(1)))
    out.index_add_(0, index, src)
    cnt = src.new_zeros((dim_size, 1))
    cnt.index_add_(0, index, torch.ones((src.size(0), 1), device=src.device,
                                        dtype=src.dtype))
    return out / cnt.clamp(min=1.0)


def scatter_max(src: torch.Tensor, index: torch.Tensor, dim_size: int):
    out = src.new_full((dim_size, src.size(1)), float("-inf"))
    idx = index.unsqueeze(1).expand_as(src)
    out = out.scatter_reduce(0, idx, src, reduce="amax", include_self=True)
    # kein In-place auf Autograd-Tensor (sonst Backward-Fehler): torch.where
    out = torch.where(torch.isinf(out), torch.zeros_like(out), out)
    return out


# ==========================================================================
# 4) Modell
# ==========================================================================
def mlp(sizes, act=nn.ReLU):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


class WaveEncoder(nn.Module):
    """1D-CNN ueber die 3-Komponenten-Wellenform -> Knoten-Embedding."""
    def __init__(self, in_ch=3, hidden=(16, 32, 64, 64), emb_dim=64):
        super().__init__()
        chs = [in_ch] + list(hidden)
        blocks = []
        for i in range(len(hidden)):
            blocks += [
                nn.Conv1d(chs[i], chs[i + 1], kernel_size=7, stride=2, padding=3),
                nn.BatchNorm1d(chs[i + 1]),
                nn.ReLU(),
            ]
        self.conv = nn.Sequential(*blocks)
        self.proj = nn.Linear(2 * hidden[-1], emb_dim)
        self.feat_dim = hidden[-1]

    def forward(self, x):                 # x: (M, 3, T)
        f = self.conv(x)                  # (M, F, T')
        pooled = torch.cat([f.mean(-1), f.amax(-1)], dim=-1)  # (M, 2F)
        h = self.proj(pooled)             # (M, D)
        return h, f


class ScatteringEncoder(nn.Module):
    """Optionaler paralleler Pfad: Wavelet Scattering Transform via scatseisnet.

    Eigenschaften:
      * Filter sind FEST (Morlet-Wavelets), keine trainierbaren Parameter
        im WST-Teil -> kein Overfitting auf die Synthetik-Verteilung.
      * Translation-stabil und glatt unter kleinen Verformungen (Mallat 2012).
      * scatseisnet ist explizit fuer seismische Signale entwickelt (Seydoux
        et al. 2020, Anak Krakatau-Studie); sinnvolle Morlet-Defaults.

    Architektur:
      * WST-Forward laeuft auf CPU (numpy) -- daher .detach() ueber den
        gesamten WST-Pfad. Das ist auch theoretisch korrekt, weil keine
        Gradienten durch nicht-lernbare Filter gebraucht werden.
      * Output (M, n_scat) wird ueber ein kleines MLP auf scat_dim projiziert
        und mit dem CNN-Embedding fusioniert.

    Performance-Hinweis: Auf der CPU ist WST ~5-10x langsamer als das CNN.
    Fuer Live-Inferenz im Schiebefenster ggf. WST-Features einmalig pro
    Fenster vor-berechnen statt jedes Mal im Forward-Pass.
    """
    def __init__(self, sampling_rate: float, n_samples: int,
                 octaves=4, resolution=4, quality=1.0, out_dim=32):
        super().__init__()
        try:
            from scatseisnet import ScatteringNetwork
        except ImportError as e:
            raise ImportError(
                "scatseisnet ist nicht installiert. "
                "Bitte 'pip install scatseisnet' ausfuehren, "
                "oder use_wst=False setzen.") from e

        # Zwei-Schicht-Scattering-Netz (Standard nach Seydoux et al.)
        self.net = ScatteringNetwork(
            {"octaves": octaves, "resolution": resolution, "quality": quality},
            {"octaves": octaves, "resolution": resolution, "quality": quality},
            bins=int(n_samples),
            sampling_rate=float(sampling_rate),
        )
        # Feature-Dimension durch Dry-Run ermitteln (haengt von Octaves/Res ab)
        with torch.no_grad():
            dummy = np.zeros((3, int(n_samples)), dtype=np.float32)
            coeffs = self.net.transform(dummy, reduce_type=np.mean)
            self.n_scat = int(sum(c.size for c in coeffs))
        # Projektion auf kompaktes Sub-Embedding
        self.proj = nn.Sequential(
            nn.Linear(self.n_scat, max(self.n_scat // 2, out_dim)),
            nn.LayerNorm(max(self.n_scat // 2, out_dim)),
            nn.ReLU(),
            nn.Linear(max(self.n_scat // 2, out_dim), out_dim),
        )
        self.out_dim = out_dim

    def _scat_features(self, x_np: np.ndarray) -> np.ndarray:
        """x_np: (M, 3, T) -> features: (M, n_scat)."""
        # scatseisnet erwartet (channels, samples); wir iterieren ueber Batch
        feats = []
        for i in range(x_np.shape[0]):
            coeffs = self.net.transform(x_np[i], reduce_type=np.mean)
            # log1p stabilisiert die Verteilung (WST-Werte sind nichtnegativ)
            fv = np.concatenate([np.log1p(c.ravel()) for c in coeffs])
            feats.append(fv.astype(np.float32))
        return np.stack(feats, axis=0)

    def forward(self, x):                  # x: (M, 3, T) Tensor
        # WST auf CPU; Gradienten brauchen wir nicht
        with torch.no_grad():
            x_np = x.detach().cpu().numpy()
            sc = self._scat_features(x_np)
            sc_t = torch.from_numpy(sc).to(x.device)
        # Nur die proj-Schicht ist trainierbar
        return self.proj(sc_t)


class EdgeMessagePassing(nn.Module):
    def __init__(self, dim, edge_dim):
        super().__init__()
        self.msg = mlp([2 * dim + edge_dim, dim, dim])
        self.upd = mlp([2 * dim, dim, dim])
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index[0], edge_index[1]
        m = self.msg(torch.cat([h[src], h[dst], edge_attr], dim=-1))  # (E, dim)
        agg = scatter_mean(m, dst, h.size(0))                         # (N, dim)
        h2 = self.upd(torch.cat([h, agg], dim=-1))
        return self.norm(h + h2)


class SeismoGNN(nn.Module):
    def __init__(self, emb_dim=64, edge_dim=3, n_layers=3,
                 n_classes=len(CLASSES), aux_head=True,
                 use_wst=False, wst_sampling_rate=40.0, wst_n_samples=3600,
                 wst_dim=32, use_mag=False):
        super().__init__()
        self.encoder = WaveEncoder(emb_dim=emb_dim)
        # Optionaler WST-Pfad parallel zum CNN
        self.use_wst = use_wst
        if use_wst:
            self.wst = ScatteringEncoder(
                sampling_rate=wst_sampling_rate,
                n_samples=wst_n_samples,
                out_dim=wst_dim)
            # Fusion: CNN-Embedding (emb_dim) + WST-Embedding (wst_dim) -> emb_dim
            self.fuse = nn.Sequential(
                nn.Linear(emb_dim + wst_dim, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.ReLU(),
            )
        self.mp = nn.ModuleList(
            [EdgeMessagePassing(emb_dim, edge_dim) for _ in range(n_layers)])
        self.graph_head = mlp([2 * emb_dim, emb_dim, n_classes])
        self.aux_head = aux_head
        if aux_head:
            # Knoten-P-Onset aus gepooltem Temporal-Feature + Knoten-Embedding
            self.node_head = mlp([self.encoder.feat_dim + emb_dim, emb_dim, 1])
        # Magnituden-Kopf (per Knoten): nutzt CNN-Feature + Knoten-Embedding
        # + Seitenkanal (log10 sigma, log10 dist). Output: (mu, logvar) ->
        # heteroskedastische Vorhersage pro Station. Aggregation zum Graph-
        # Wert per inverse-Varianz im forward().
        self.use_mag = use_mag
        if use_mag:
            self.mag_head = mlp([self.encoder.feat_dim + emb_dim + 2,
                                 emb_dim, 2])

    def forward(self, b):
        h, f = self.encoder(b["x"])               # (N, D), (N, F, T')
        if self.use_wst:
            # WST-Features parallel berechnen und mit CNN-Embedding fusionieren.
            # h_wst hat den festen, nicht-trainierbaren Wavelet-Anteil, h den
            # adaptiven CNN-Anteil. Beide kodieren komplementaere Aspekte.
            h_wst = self.wst(b["x"])              # (N, wst_dim)
            h = self.fuse(torch.cat([h, h_wst], dim=-1))   # (N, emb_dim)
        for layer in self.mp:
            h = layer(h, b["edge_index"], b["edge_attr"])
        # Graph-Readout (mean + max ueber Knoten je Graph)
        g_mean = scatter_mean(h, b["batch"], b["num_graphs"])
        g_max = scatter_max(h, b["batch"], b["num_graphs"])
        logits = self.graph_head(torch.cat([g_mean, g_max], dim=-1))
        node_onset = None
        if self.aux_head:
            ft = f.mean(-1)                        # (N, F)
            node_onset = torch.sigmoid(
                self.node_head(torch.cat([ft, h], dim=-1)).squeeze(-1))  # (N,)

        # Magnituden-Kopf: per-Knoten (mu, logvar) -> Graph-Aggregation
        # ueber inverse-Varianz-Gewichtung (Mit-Stationen mit hoeherer
        # Konfidenz tragen mehr bei -- das ist der formal korrekte
        # Aggregator unter Gauss-Annahme).
        mag_pred = None        # (G,) Mittelwert
        mag_logvar = None      # (G,) aggregierte log-Varianz
        if self.use_mag:
            ft = f.mean(-1)                                # (N, F)
            mag_in = torch.cat([ft, h, b["node_amp"]], dim=-1)  # (N, F+D+2)
            out = self.mag_head(mag_in)                    # (N, 2)
            mu_n = out[:, 0]                               # (N,)
            logvar_n = out[:, 1].clamp(-6.0, 4.0)          # numerisch beschraenkt
            prec_n = torch.exp(-logvar_n)                  # 1/sigma^2
            # Inverse-Varianz-Aggregation pro Graph
            num = scatter_mean(
                (prec_n * mu_n).unsqueeze(-1), b["batch"], b["num_graphs"]
            ).squeeze(-1)
            den = scatter_mean(
                prec_n.unsqueeze(-1), b["batch"], b["num_graphs"]
            ).squeeze(-1).clamp(min=1e-8)
            mag_pred = num / den
            # aggregierte log-Varianz = log(1 / sum(prec)); fuer scatter_mean
            # mit Mittelwert: var_graph ~ 1 / (n_knoten * mean(prec))
            mag_logvar = -torch.log(den)

        return logits, node_onset, mag_pred, mag_logvar


# ==========================================================================
# 5) Training / Evaluation
# ==========================================================================
def run_epoch(model, loader, optimizer, device, aux_weight, mag_weight=0.0,
              train=True, _progress=None, _task=None):
    model.train(train)
    tot_loss = tot_cls = tot_aux = tot_mag = 0.0
    mag_abs_err_sum = 0.0; mag_n = 0
    n_correct = n_total = 0
    det_correct = det_total = 0
    for b in loader:
        for k in ("x", "edge_index", "edge_attr", "y", "node_p",
                  "node_mask", "node_amp", "mag", "mag_mask", "batch"):
            b[k] = b[k].to(device)
        logits, node_onset, mag_pred, mag_logvar = model(b)
        loss_cls = F.cross_entropy(logits, b["y"])
        loss = loss_cls
        loss_aux = torch.tensor(0.0, device=device)
        if node_onset is not None and aux_weight > 0:
            mask = b["node_mask"]
            if mask.any():
                loss_aux = F.mse_loss(node_onset[mask], b["node_p"][mask])
                loss = loss + aux_weight * loss_aux

        # Heteroskedastische Gauss-NLL fuer die Magnitude:
        #   L = 0.5 * (logvar + (mag - mu)^2 * exp(-logvar))
        # Vorteil gegenueber reinem MSE: das Netz lernt eine Unsicherheit
        # pro Event und gewichtet schwierige Events nicht uebermassig.
        loss_mag = torch.tensor(0.0, device=device)
        if mag_pred is not None and mag_weight > 0:
            mm = b["mag_mask"]
            if mm.any():
                diff = (b["mag"][mm] - mag_pred[mm])
                lv = mag_logvar[mm]
                loss_mag = 0.5 * (lv + diff.pow(2) * torch.exp(-lv)).mean()
                loss = loss + mag_weight * loss_mag
                # MAE als interpretierbare Metrik
                mag_abs_err_sum += float(diff.abs().sum().detach())
                mag_n += int(mm.sum())

        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        bs = b["num_graphs"]
        tot_loss += float(loss.detach()) * bs
        tot_cls += float(loss_cls.detach()) * bs
        tot_aux += float(loss_aux.detach()) * bs
        tot_mag += float(loss_mag.detach()) * bs
        pred = logits.argmax(-1)
        n_correct += int((pred == b["y"]).sum())
        n_total += bs
        # Detektion: Event (>0) vs NOISE (==0)
        det_pred = (pred > 0).long()
        det_true = (b["y"] > 0).long()
        det_correct += int((det_pred == det_true).sum())
        det_total += bs
        if _progress is not None and _task is not None:
            cur_acc = n_correct / max(n_total, 1)
            cur_loss = tot_loss / max(n_total, 1)
            _progress.update(_task, advance=1,
                             loss=f"{cur_loss:.3f}", acc=f"{cur_acc:.3f}")

    return {
        "loss": tot_loss / max(n_total, 1),
        "loss_cls": tot_cls / max(n_total, 1),
        "loss_aux": tot_aux / max(n_total, 1),
        "loss_mag": tot_mag / max(n_total, 1),
        "mag_mae": mag_abs_err_sum / mag_n if mag_n > 0 else float("nan"),
        "acc_class": n_correct / max(n_total, 1),
        "acc_detect": det_correct / max(det_total, 1),
    }


def split_loaders(dataset, val_frac, batch_size, seed=0):
    n = len(dataset)
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n_val = max(1, int(round(val_frac * n)))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    tr = torch.utils.data.Subset(dataset, train_idx.tolist())
    va = torch.utils.data.Subset(dataset, val_idx.tolist())
    mk = lambda ds, sh: torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=sh, collate_fn=collate_graphs)
    return mk(tr, True), mk(va, False)


def save_training_log(out_path: str, metadata: dict, history: List[dict]):
    """Speichert Trainings-Metadaten und -Historie als JSON-Sidecar."""
    log = {"metadata": metadata, "history": history}
    log_path = out_path.replace(".pt", "_history.json")
    if not log_path.endswith("_history.json"):
        log_path = out_path + "_history.json"
    with open(log_path, "w") as fh:
        json.dump(log, fh, indent=2, default=str)
    return log_path


def plot_history(log_path: str, save_png: bool = True, show: bool = False):
    """Liest eine _history.json und zeichnet die Trainings-Kurven."""
    try:
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plot] matplotlib nicht verfuegbar -- pip install matplotlib")
        return

    with open(log_path) as fh:
        log = json.load(fh)

    history = log["history"]
    meta = log.get("metadata", {})
    epochs = [h["epoch"] for h in history]
    use_mag = any(
        not (h["train"].get("mag_mae") != h["train"].get("mag_mae"))  # not NaN
        and h["train"].get("mag_mae") is not None
        for h in history
    )
    has_mag = use_mag and all(
        h["train"].get("mag_mae") is not None for h in history
    ) and not all(
        math.isnan(h["train"]["mag_mae"]) for h in history
    )

    n_rows = 3 if has_mag else 2
    fig, axes = plt.subplots(n_rows, 1, figsize=(10, 3.5 * n_rows), sharex=True)

    def _get(key, split):
        vals = []
        for h in history:
            v = h[split].get(key, float("nan"))
            vals.append(float("nan") if v is None else v)
        return vals

    # Loss
    ax = axes[0]
    ax.plot(epochs, _get("loss", "train"), label="train loss", color="steelblue")
    ax.plot(epochs, _get("loss", "val"), label="val loss", color="tomato")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Accuracy
    ax = axes[1]
    ax.plot(epochs, _get("acc_class", "train"), "--", label="train acc_class",
            color="steelblue", alpha=0.7)
    ax.plot(epochs, _get("acc_class", "val"), "--", label="val acc_class",
            color="tomato", alpha=0.7)
    ax.plot(epochs, _get("acc_detect", "train"), label="train acc_detect",
            color="steelblue")
    ax.plot(epochs, _get("acc_detect", "val"), label="val acc_detect",
            color="tomato")
    best_ep = meta.get("best_epoch")
    if best_ep is not None:
        ax.axvline(best_ep, color="gold", linestyle=":", linewidth=1.5,
                   label=f"best ep {best_ep}")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    if has_mag:
        ax = axes[2]
        tr_mae = _get("mag_mae", "train")
        va_mae = _get("mag_mae", "val")
        ax.plot(epochs, tr_mae, label="train mag_mae", color="steelblue")
        ax.plot(epochs, va_mae, label="val mag_mae", color="tomato")
        ax.set_ylabel("Mag MAE")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Epoche")
    title_parts = [f"GNN-Detektor Training"]
    if meta.get("args"):
        a = meta["args"]
        title_parts.append(
            f"emb={a.get('emb_dim')} layers={a.get('layers')} "
            f"lr={a.get('lr')} bs={a.get('batch_size')}"
        )
    if meta.get("timestamp"):
        title_parts.append(meta["timestamp"])
    fig.suptitle("\n".join(title_parts), fontsize=10)
    fig.tight_layout()

    if save_png:
        png_path = log_path.replace("_history.json", "_history.png")
        fig.savefig(png_path, dpi=120, bbox_inches="tight")
        if _RICH:
            console.print(f"[green]Plot gespeichert:[/green] {png_path}")
        else:
            print(f"[plot] gespeichert: {png_path}")
    if show:
        plt.show()
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description="GNN-Detektor fuer VT/LF/DLF vs Noise.")
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--emb-dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--aux-weight", type=float, default=0.2)
    p.add_argument("--n-samples", type=int, default=None,
                   help="Feste Fensterlaenge T (Default: aus Daten ableiten).")
    # Optionaler Wavelet-Scattering-Pfad parallel zum CNN
    p.add_argument("--use-wst", action="store_true",
                   help="Parallelen Wavelet-Scattering-Encoder (scatseisnet) "
                        "neben dem CNN einbauen. Liefert feste, translations-"
                        "stabile Multi-Skalen-Features; nuetzlich fuer LF/DLF "
                        "(emergent, niederfrequent). Erfordert "
                        "'pip install scatseisnet'.")
    p.add_argument("--wst-sampling-rate", type=float, default=40.0,
                   help="Abtastrate fuer WST. Muss zum Trainingsdatensatz "
                        "passen (= 1/dt).")
    p.add_argument("--wst-dim", type=int, default=32,
                   help="WST-Sub-Embedding-Dimension nach der Projektion.")
    # Optionale Kohaerenz-Kanten-Features (Operator-Framework Def. 5.1)
    p.add_argument("--use-coherence", action="store_true",
                   help="Inter-Stations-Kohaerenz-Features auf Kanten "
                        "verwenden (max-CC, Lag, Banden-Kohaerenz). "
                        "Liefert dem GNN explizit die stationsuebergreifende "
                        "Evidenz, die A6-DFMSD manuell ausnutzt -- besonders "
                        "wichtig fuer schwache, emergente LF/DLF-Signale.")
    # Optionaler Magnituden-Kopf
    p.add_argument("--use-mag", action="store_true",
                   help="Magnituden-Kopf zusaetzlich zum Klassen-Kopf "
                        "trainieren. Nutzt log10(sigma) und log10(dist) "
                        "pro Knoten als Seitenkanal und liefert eine "
                        "heteroskedastische Schaetzung mit Unsicherheits-"
                        "intervall.")
    p.add_argument("--mag-weight", type=float, default=0.5,
                   help="Gewicht des Magnituden-Loss im Gesamt-Loss. "
                        "Heteroskedastische NLL ist von Hause aus klein, "
                        "0.5 ist eine vernuenftige Default-Gewichtung.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="gnn_detector.pt")
    p.add_argument("--plot", action="store_true",
                   help="Trainingshistorie nach dem Training als PNG speichern "
                        "(erfordert matplotlib).")
    p.add_argument("--plot-show", action="store_true",
                   help="Plot zusaetzlich interaktiv anzeigen.")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if _RICH:
        cfg_tbl = Table(show_header=False, box=None, padding=(0, 1))
        cfg_tbl.add_column("Key", style="bold cyan")
        cfg_tbl.add_column("Value", style="white")
        cfg_tbl.add_row("dataset", args.dataset_dir)
        cfg_tbl.add_row("device", args.device)
        cfg_tbl.add_row("epochs", str(args.epochs))
        cfg_tbl.add_row("batch_size", str(args.batch_size))
        cfg_tbl.add_row("lr", str(args.lr))
        cfg_tbl.add_row("emb_dim / layers", f"{args.emb_dim} / {args.layers}")
        cfg_tbl.add_row("aux_weight", str(args.aux_weight))
        cfg_tbl.add_row("coherence", str(args.use_coherence))
        cfg_tbl.add_row("wst", str(args.use_wst))
        cfg_tbl.add_row("mag", f"{args.use_mag} (w={args.mag_weight})")
        cfg_tbl.add_row("output", args.out)
        console.print(Panel(cfg_tbl, title="[bold]GNN-Detektor Konfiguration",
                            border_style="blue"))

    ds = SeismoGraphDataset(args.dataset_dir, T=args.n_samples,
                            use_coherence=args.use_coherence)
    train_loader, val_loader = split_loaders(
        ds, args.val_frac, args.batch_size, seed=args.seed)

    # edge_dim: 3 Geometriefeatures + ggf. 4 Kohaerenzfeatures
    edge_dim = 3 + (N_COHERENCE_FEATS if args.use_coherence else 0)

    model = SeismoGNN(
        emb_dim=args.emb_dim, n_layers=args.layers,
        edge_dim=edge_dim,
        aux_head=(args.aux_weight > 0),
        use_wst=args.use_wst,
        wst_sampling_rate=args.wst_sampling_rate,
        wst_n_samples=ds.T,
        wst_dim=args.wst_dim,
        use_mag=args.use_mag,
    ).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if _RICH:
        console.print(
            f"[bold]Modell:[/bold] {n_params:,} trainierbare Parameter | "
            f"train={len(train_loader.dataset)} / val={len(val_loader.dataset)} Graphen"
        )
        console.rule("[bold blue]Training")
    else:
        print(f"[model] {n_params:,} Parameter | "
              f"train={len(train_loader.dataset)} val={len(val_loader.dataset)}")

    best_val = -1.0
    best_epoch = 0
    history: List[dict] = []

    # Klassenverteilung fuer Metadaten
    counts = np.bincount([g.y for g in ds.graphs], minlength=len(CLASSES))
    class_counts = {CLASSES[i]: int(counts[i]) for i in range(len(CLASSES))}

    if _RICH:
        batch_prog = Progress(
            TextColumn("  {task.description}"),
            BarColumn(bar_width=28),
            MofNCompleteColumn(),
            TextColumn("loss=[cyan]{task.fields[loss]}[/cyan]"
                       " acc=[green]{task.fields[acc]}[/green]"),
            console=console,
            transient=True,
        )
        epoch_prog = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]Epoch {task.fields[ep]:>3}/{task.fields[n_ep]}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        )
        with epoch_prog, batch_prog:
            ep_task = epoch_prog.add_task(
                "Training", total=args.epochs, ep=0, n_ep=args.epochs)
            for ep in range(1, args.epochs + 1):
                epoch_prog.update(ep_task, ep=ep)

                tr_task = batch_prog.add_task(
                    f"[cyan]train ep {ep}",
                    total=len(train_loader), loss="?.???", acc="?.???")
                tr = run_epoch(model, train_loader, opt, args.device,
                               args.aux_weight, mag_weight=args.mag_weight,
                               train=True, _progress=batch_prog, _task=tr_task)
                batch_prog.remove_task(tr_task)

                va_task = batch_prog.add_task(
                    f"[green]val   ep {ep}",
                    total=len(val_loader), loss="?.???", acc="?.???")
                with torch.no_grad():
                    va = run_epoch(model, val_loader, opt, args.device,
                                   args.aux_weight, mag_weight=args.mag_weight,
                                   train=False, _progress=batch_prog, _task=va_task)
                batch_prog.remove_task(va_task)

                epoch_prog.advance(ep_task)

                saved = va["acc_detect"] > best_val
                if saved:
                    best_val = va["acc_detect"]
                    best_epoch = ep
                    torch.save({"model": model.state_dict(),
                                "classes": CLASSES, "T": ds.T,
                                "args": vars(args),
                                "best_epoch": best_epoch,
                                "best_val_acc_detect": best_val}, args.out)
                history.append({"epoch": ep, "train": tr, "val": va,
                                "best": saved})

                mag_str = (f"  mag_mae [yellow]{tr['mag_mae']:.2f}[/yellow]/"
                           f"[yellow]{va['mag_mae']:.2f}[/yellow]"
                           if args.use_mag else "")
                saved_str = "  [bold green]** best **[/bold green]" if saved else ""
                console.print(
                    f"Ep [bold]{ep:3d}[/bold]  "
                    f"train loss [white]{tr['loss']:.3f}[/white] "
                    f"acc_cls [white]{tr['acc_class']:.3f}[/white] "
                    f"acc_det [white]{tr['acc_detect']:.3f}[/white]  "
                    f"val loss [cyan]{va['loss']:.3f}[/cyan] "
                    f"acc_cls [cyan]{va['acc_class']:.3f}[/cyan] "
                    f"acc_det [bold cyan]{va['acc_detect']:.3f}[/bold cyan]"
                    f"{mag_str}{saved_str}"
                )

        console.print(Panel(
            f"[bold green]Bestes val acc_detect = {best_val:.3f}[/bold green] "
            f"(Epoche {best_epoch})\n"
            f"Modell gespeichert nach [bold]{args.out}[/bold]",
            title="[bold]Fertig", border_style="green",
        ))
    else:
        for ep in range(1, args.epochs + 1):
            tr = run_epoch(model, train_loader, opt, args.device,
                           args.aux_weight, mag_weight=args.mag_weight,
                           train=True)
            with torch.no_grad():
                va = run_epoch(model, val_loader, opt, args.device,
                               args.aux_weight, mag_weight=args.mag_weight,
                               train=False)
            mag_str = (f" mag_mae {tr['mag_mae']:.2f}/{va['mag_mae']:.2f}"
                       if args.use_mag else "")
            print(f"ep {ep:3d} | train loss {tr['loss']:.3f} "
                  f"acc_cls {tr['acc_class']:.3f} acc_det {tr['acc_detect']:.3f} "
                  f"|| val loss {va['loss']:.3f} acc_cls {va['acc_class']:.3f} "
                  f"acc_det {va['acc_detect']:.3f}{mag_str}")
            saved = va["acc_detect"] > best_val
            if saved:
                best_val = va["acc_detect"]
                best_epoch = ep
                torch.save({"model": model.state_dict(),
                            "classes": CLASSES, "T": ds.T,
                            "args": vars(args),
                            "best_epoch": best_epoch,
                            "best_val_acc_detect": best_val}, args.out)
            history.append({"epoch": ep, "train": tr, "val": va, "best": saved})
        print(f"[done] bestes val acc_detect={best_val:.3f} -> {args.out}")

    # Trainingshistorie und Metadaten speichern
    metadata = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "args": vars(args),
        "n_params": n_params,
        "T": ds.T,
        "classes": CLASSES,
        "class_counts": class_counts,
        "train_size": len(train_loader.dataset),
        "val_size": len(val_loader.dataset),
        "best_epoch": best_epoch,
        "best_val_acc_detect": best_val,
    }
    log_path = save_training_log(args.out, metadata, history)
    if _RICH:
        console.print(f"[green]Trainingslog:[/green] {log_path}")
    else:
        print(f"[done] Trainingslog: {log_path}")

    if args.plot or args.plot_show:
        plot_history(log_path, save_png=args.plot, show=args.plot_show)


if __name__ == "__main__":
    main()