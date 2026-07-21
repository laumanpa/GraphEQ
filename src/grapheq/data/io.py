"""Dataset I/O: build_graph, SeismoGraphDataset, collate, and evaluation loading."""
from __future__ import annotations

import concurrent.futures
import glob
import hashlib
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.utils.data

from .schema import Graph, CLASSES, CLASS_TO_IDX, SCHEMA_VERSION, K_MAX_PICKS
from .stf_summary import compute_stf_summary
from .. import registry as _reg
# Importing features triggers all built-in edge/node registrations
from ..features import geometry as _  # noqa: F401
from ..features import coherence as _  # noqa: F401
from ..features import normalize as _  # noqa: F401
from ..features.normalize import group_by_station, fix_length

try:
    from rich.console import Console
    from rich.progress import (
        Progress, BarColumn, TextColumn, TimeElapsedColumn,
        TimeRemainingColumn, MofNCompleteColumn, SpinnerColumn,
    )
    from rich.table import Table
    _RICH = True
    console = Console()
except ImportError:
    _RICH = False
    console = None  # type: ignore

# Default edge feature list (no coherence).  Users add "coherence_cc" to enable.
DEFAULT_EDGE_FEATURES = ["geodesic"]
DEFAULT_NODE_NORMALIZER = "waveform_mad"

# Total temporal downsampling of the default WaveEncoder (4 conv blocks, stride 2
# each -> 2**4 = 16).  Used to convert pick times (samples) to the encoder's
# output bin units for node_picks.  Must be updated if the encoder's `hidden`
# tuple length changes (see models/encoders.py::WaveEncoder).
T_PRIME_STRIDE = 16


def _phase_list(phases: dict, sta: str) -> List[dict]:
    """Return the list of phase-pick dicts for one station.

    Accepts both the legacy single-dict format (``{"tP":.., "tS":..}``) and the
    multi-source list format (``[{"tP":.., "tS":.., "src":0}, ...]``) written by
    ``synthesis.generate_event``, so cached/older catalogs stay loadable.
    """
    v = phases.get(sta)
    if v is None:
        return []
    return v if isinstance(v, list) else [v]

# ---------------------------------------------------------------------------
# Graph disk cache
# ---------------------------------------------------------------------------

_CACHE_DIR_NAME = ".graph_cache"


def _cache_key(edge_features: List[str], node_normalizer: str,
               T: int, mtime_ns: int) -> str:
    s = ("|".join(sorted(edge_features))
         + f":{node_normalizer}:{T}:{mtime_ns}:schema{SCHEMA_VERSION}")
    return hashlib.md5(s.encode()).hexdigest()[:12]


def _load_graph_cache(cache_dir: Optional[str], eid: str,
                      edge_features: List[str], node_normalizer: str,
                      T: int, mtime_ns: int):
    if cache_dir is None:
        return None
    key = _cache_key(edge_features, node_normalizer, T, mtime_ns)
    path = os.path.join(cache_dir, f"{eid}_{key}.pt")
    if os.path.exists(path):
        try:
            return torch.load(path, weights_only=False)
        except Exception:
            try:
                os.remove(path)
            except OSError:
                pass
    return None


def _save_graph_cache(g, cache_dir: Optional[str], eid: str,
                      edge_features: List[str], node_normalizer: str,
                      T: int, mtime_ns: int) -> None:
    if cache_dir is None or g is None:
        return
    key = _cache_key(edge_features, node_normalizer, T, mtime_ns)
    path = os.path.join(cache_dir, f"{eid}_{key}.pt")
    torch.save(g, path)


def _build_one_cached(args: Tuple) -> Optional["Graph"]:
    """Build (or load from cache) a single graph. Safe for ProcessPoolExecutor."""
    npz_path, label, T, edge_features, node_normalizer, cache_dir = args
    eid = _eid_from_path(npz_path)
    mtime_ns = os.stat(npz_path).st_mtime_ns
    g = _load_graph_cache(cache_dir, eid, edge_features, node_normalizer, T, mtime_ns)
    if g is not None:
        return g
    g = build_graph(npz_path, label, T,
                    edge_features=edge_features, node_normalizer=node_normalizer)
    _save_graph_cache(g, cache_dir, eid, edge_features, node_normalizer, T, mtime_ns)
    return g


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph_from_arrays(
        data: np.ndarray,
        codes: List[str],
        dt: float,
        label: dict,
        T: int,
        edge_features: Optional[List[str]] = None,
        node_normalizer: str = DEFAULT_NODE_NORMALIZER,
        use_coherence: bool = False) -> Optional[Graph]:
    """Build a Graph from in-memory waveform arrays.

    This is the array-level core used by both ``build_graph`` (which loads
    from an .npz file) and the inference pipeline (which streams waveforms
    from an SDS archive).  Keeping it in one place ensures that training,
    evaluation, and inference all see identical graph construction.

    Parameters
    ----------
    data
        ``(n_channels, n_samples)`` float32 waveform stack.
    codes
        Length-``n_channels`` list of ``"<net>.<sta>..<cha>"`` strings.
    dt
        Sampling interval in seconds.
    label
        Event metadata dict.  For inference, a minimal label is sufficient:
        ``{"stations": [{"sta": ..., "lat": ..., "lon": ..., "dist_m": ...}],
        "event_class": "NOISE"}``.  P-onset and magnitude fields are
        optional; missing values become NaN/False side channels.
    T
        Window length in samples (waveforms are zero-padded / cropped to T).
    edge_features
        Ordered list of registered edge-feature names; defaults to
        ``DEFAULT_EDGE_FEATURES`` (or ``["geodesic", "coherence_cc"]`` for
        the backward-compat ``use_coherence`` flag).
    """
    if edge_features is None:
        edge_features = (["geodesic", "coherence_cc"] if use_coherence
                         else DEFAULT_EDGE_FEATURES)

    by_sta = group_by_station(data, codes)
    stations_meta = {s["sta"]: s for s in label.get("stations", [])}
    stas = [s for s in by_sta.keys() if s in stations_meta]
    if len(stas) < 2:
        return None

    # Deterministic station shuffling per event so the model never sees a
    # fixed station order.  In inference (no event_id), the same shuffle
    # would not matter, but we keep the code path identical.
    _eid_hash = hashlib.md5(str(label.get("event_id", "")).encode()).hexdigest()
    rng_local = np.random.default_rng(int(_eid_hash, 16) % (2**32))
    rng_local.shuffle(stas)

    norm_fn = _reg.lookup("node_normalizer", node_normalizer)

    xs_norm, xs_raw, sigmas = [], [], []
    for s in stas:
        xn = fix_length(by_sta[s], T)
        xs_raw.append(xn.astype(np.float32))
        x_n, sig = norm_fn(xn, stations_meta.get(s, {}))
        xs_norm.append(x_n)
        sigmas.append(sig)
    x = torch.from_numpy(np.stack(xs_norm, axis=0)).float()  # (N, 3, T)

    edge_fns = [_reg.lookup("edge_feature", name) for name in edge_features]
    src, dst, eattr = [], [], []
    for i in range(len(stas)):
        for j in range(len(stas)):
            if i == j:
                continue
            feats: List[float] = []
            for fn in edge_fns:
                feats += fn(xs_raw[i], xs_raw[j], dt,
                            stations_meta[stas[i]], stations_meta[stas[j]])
            src.append(i)
            dst.append(j)
            eattr.append(feats)
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.tensor(eattr, dtype=torch.float)

    y = CLASS_TO_IDX.get(label.get("event_class", "NOISE"), 0)

    node_p = torch.full((len(stas),), float("nan"))
    node_mask = torch.zeros(len(stas), dtype=torch.bool)
    t_start = label.get("t_start_rel_source_s", None)
    phases = label.get("phases_rel_source_s", {}) or {}
    if t_start is not None:
        for k, s in enumerate(stas):
            plist = [p for p in _phase_list(phases, s) if p.get("tP") is not None]
            if not plist:
                continue
            tp = min(p["tP"] for p in plist)   # earliest arrival (any source)
            frac = (tp - t_start) / (T * dt)
            if 0.0 <= frac <= 1.0:
                node_p[k] = frac
                node_mask[k] = True

    # Multi-event picks: up to K_MAX_PICKS onsets per station, in encoder-output
    # bin units. Times, not a pre-rendered target sequence, are cached — sigma_label
    # is a loss hyperparameter and must stay tunable without a cache rebuild.
    node_picks = torch.full((len(stas), K_MAX_PICKS), float("nan"))
    node_pick_mask = torch.zeros((len(stas), K_MAX_PICKS), dtype=torch.bool)
    if t_start is not None:
        dt_bin = dt * T_PRIME_STRIDE
        n_bins = T / T_PRIME_STRIDE
        for k, s in enumerate(stas):
            plist = sorted(
                (p for p in _phase_list(phases, s) if p.get("tP") is not None),
                key=lambda p: p["tP"])
            j = 0
            for p in plist:
                if j >= K_MAX_PICKS:
                    break
                b = (p["tP"] - t_start) / dt_bin
                if 0.0 <= b <= n_bins - 1:
                    node_picks[k, j] = b
                    node_pick_mask[k, j] = True
                    j += 1

    # Magnitude side-channel: (log10(sigma), log10(dist_m)) per node.
    dists = []
    for s in stas:
        plist = _phase_list(phases, s)
        d = plist[0].get("dist_m") if plist else None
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

    mag_raw = label.get("magnitude", None)
    mag_valid = (mag_raw is not None) and (label.get("event_class") != "NOISE")
    mag_val = float(mag_raw) if mag_valid else float("nan")

    # STF identifiable summary (psi_STF)
    is_noise = label.get("event_class") == "NOISE"
    stf_dict = label.get("stf", {}) or {}
    if stf_dict and not is_noise:
        stf_stats = compute_stf_summary(stf_dict)
        stf_valid = all(
            v == v  # NaN check (NaN != NaN)
            for v in stf_stats.values()
        )
    else:
        stf_stats = {"fc_hz": float("nan"), "n_falloff": float("nan"),
                     "dur_s": float("nan"), "centroid_hz": float("nan"),
                     "complexity": float("nan")}
        stf_valid = False

    # Source physics: depth, CLVD fraction, ISO fraction
    depth_m = label.get("depth_m", None)
    clvd_frac = label.get("clvd_frac", None)
    iso_frac = label.get("iso_frac", None)
    src_valid = (
        not is_noise
        and depth_m is not None
        and clvd_frac is not None
        and iso_frac is not None
    )
    if src_valid:
        src_depth = float(np.log10(max(float(depth_m) / 1000.0, 0.01)))  # log10(km)
        src_clvd = float(np.clip(float(clvd_frac), 0.0, 1.0))
        src_iso = float(np.clip(float(iso_frac), 0.0, 1.0))
    else:
        src_depth = float("nan")
        src_clvd = float("nan")
        src_iso = float("nan")

    return Graph(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y,
                 node_p=node_p, node_mask=node_mask,
                 node_amp=node_amp, mag=mag_val, mag_valid=mag_valid,
                 node_picks=node_picks, node_pick_mask=node_pick_mask,
                 stf_fc=stf_stats["fc_hz"],
                 stf_n=stf_stats["n_falloff"],
                 stf_dur=stf_stats["dur_s"],
                 stf_centroid=stf_stats["centroid_hz"],
                 stf_complex=stf_stats["complexity"],
                 stf_valid=stf_valid,
                 src_depth=src_depth,
                 src_clvd=src_clvd,
                 src_iso=src_iso,
                 src_valid=src_valid), stas


def build_graph(npz_path: str, label: dict, T: int,
                edge_features: Optional[List[str]] = None,
                node_normalizer: str = DEFAULT_NODE_NORMALIZER,
                # backward compat
                use_coherence: bool = False) -> Optional[Graph]:
    """Load one event .npz + catalog label and return a Graph or None.

    Thin wrapper around ``build_graph_from_arrays``: handles disk I/O,
    then delegates to the array-based core so training, evaluation, and
    inference use identical graph construction.
    """
    z = np.load(npz_path, allow_pickle=True)
    data = z["data"].astype(np.float32)
    codes = [str(c) for c in z["channel_codes"]]
    dt = float(z["dt"])

    result = build_graph_from_arrays(
        data, codes, dt, label, T,
        edge_features=edge_features,
        node_normalizer=node_normalizer,
        use_coherence=use_coherence)
    if result is None:
        return None
    graph, _stas = result
    return graph


def _eid_from_path(p: str) -> str:
    return os.path.basename(p)[len("event_"):-len(".npz")]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SeismoGraphDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_dir: str, T: Optional[int] = None,
                 edge_features: Optional[List[str]] = None,
                 node_normalizer: str = DEFAULT_NODE_NORMALIZER,
                 cache: bool = True,
                 num_workers: int = 0,
                 # backward compat
                 use_coherence: bool = False):
        self.dir = dataset_dir

        if edge_features is None:
            edge_features = (["geodesic", "coherence_cc"] if use_coherence
                             else DEFAULT_EDGE_FEATURES)
        self.edge_features = edge_features
        self.node_normalizer = node_normalizer
        self.edge_dim = _reg.total_dim("edge_feature", edge_features)

        self.catalog: Dict[str, dict] = {}
        cat_path = os.path.join(dataset_dir, "catalog.jsonl")
        if not os.path.exists(cat_path):
            raise SystemExit(f"catalog.jsonl not found in {dataset_dir}")
        with open(cat_path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                lab = json.loads(line)
                self.catalog[lab["event_id"]] = lab

        self.paths = sorted(glob.glob(os.path.join(dataset_dir, "event_*.npz")))
        if not self.paths:
            raise SystemExit(f"No event_*.npz found in {dataset_dir}")

        if T is None:
            if _RICH:
                with console.status("[cyan]Determining window length (T) from data..."):
                    T = self._infer_T()
            else:
                print("[data] Determining window length T ...")
                T = self._infer_T()
        self.T = T
        if _RICH:
            console.print(f"[green]Window length:[/green] T={self.T} samples  "
                          f"edge_features={self.edge_features}  edge_dim={self.edge_dim}")

        # Setup disk cache directory
        cache_dir = os.path.join(dataset_dir, _CACHE_DIR_NAME) if cache else None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

        # Separate catalog misses from valid events before launching workers
        valid_tasks: List[Tuple] = []
        self.graphs: List[Graph] = []
        skipped = 0
        for p in self.paths:
            lab = self.catalog.get(_eid_from_path(p))
            if lab is None:
                skipped += 1
            else:
                valid_tasks.append(
                    (p, lab, self.T, self.edge_features, self.node_normalizer, cache_dir))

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
                    "[bold cyan]Building graphs...",
                    total=len(self.paths), ok=0, skip=0,
                )
                if skipped:
                    prog.update(task, advance=skipped, ok=0, skip=skipped)
                if num_workers > 0:
                    with concurrent.futures.ProcessPoolExecutor(
                            max_workers=num_workers) as pool:
                        futures = [pool.submit(_build_one_cached, t)
                                   for t in valid_tasks]
                        for fut in concurrent.futures.as_completed(futures):
                            try:
                                g = fut.result()
                            except Exception:
                                g = None
                            if g is None:
                                skipped += 1
                            else:
                                self.graphs.append(g)
                            prog.update(task, advance=1,
                                        ok=len(self.graphs), skip=skipped)
                else:
                    for t in valid_tasks:
                        g = _build_one_cached(t)
                        if g is None:
                            skipped += 1
                        else:
                            self.graphs.append(g)
                        prog.update(task, advance=1,
                                    ok=len(self.graphs), skip=skipped)
        else:
            if num_workers > 0:
                with concurrent.futures.ProcessPoolExecutor(
                        max_workers=num_workers) as pool:
                    for g in pool.map(_build_one_cached, valid_tasks):
                        if g is None:
                            skipped += 1
                        else:
                            self.graphs.append(g)
            else:
                for t in valid_tasks:
                    g = _build_one_cached(t)
                    if g is None:
                        skipped += 1
                    else:
                        self.graphs.append(g)

        if not self.graphs:
            raise SystemExit("No valid graphs built.")

        counts = np.bincount([g.y for g in self.graphs], minlength=len(CLASSES))
        if _RICH:
            console.print(
                f"[bold green]{len(self.graphs)}[/bold green] graphs loaded "
                f"(T={self.T}), [red]{skipped}[/red] skipped."
            )
            tbl = Table(title="Class distribution", show_header=True,
                        header_style="bold magenta")
            tbl.add_column("Class", style="cyan")
            tbl.add_column("Count", justify="right")
            tbl.add_column("Fraction", justify="right")
            total = len(self.graphs)
            for i, cls in enumerate(CLASSES):
                n = int(counts[i])
                tbl.add_row(cls, str(n), f"{n/total:.1%}")
            console.print(tbl)
        else:
            print(f"[data] {len(self.graphs)} graphs loaded (T={self.T}), "
                  f"{skipped} skipped.")
            print("[data] Classes:",
                  {CLASSES[i]: int(counts[i]) for i in range(len(CLASSES))})

    def _infer_T(self) -> int:
        cfg_path = os.path.join(self.dir, "gen_config.json")
        ns = []
        for p in self.paths[:200]:
            z = np.load(p, allow_pickle=True)
            ns.append(int(z["data"].shape[1]))
        if os.path.exists(cfg_path):
            with open(cfg_path) as fh:
                cfg = json.load(fh).get("config", {})
            window_s = cfg.get("window_s", None)
            if window_s and ns:
                dt = float(np.load(self.paths[0], allow_pickle=True)["dt"])
                return int(round(window_s / dt))
        return int(np.median(ns)) if ns else 3600

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------

def collate_graphs(batch: List[Graph]) -> dict:
    """Block-diagonal batching with batch-index vector (PyG-style pattern)."""
    xs, edge_indices, edge_attrs = [], [], []
    ys, node_ps, node_masks, batch_idx = [], [], [], []
    node_amps, mags, mag_masks = [], [], []
    node_picks_l, node_pick_masks_l = [], []
    stf_fc_l, stf_n_l, stf_dur_l, stf_centroid_l, stf_complex_l = [], [], [], [], []
    stf_mask_l = []
    src_depth_l, src_clvd_l, src_iso_l, src_mask_l = [], [], [], []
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
        node_picks_l.append(g.node_picks)
        node_pick_masks_l.append(g.node_pick_mask)
        mags.append(g.mag if g.mag_valid else 0.0)
        mag_masks.append(bool(g.mag_valid))
        batch_idx.append(torch.full((n,), gi, dtype=torch.long))
        node_offset += n
        stf_fc_l.append(float(g.stf_fc))
        stf_n_l.append(float(g.stf_n))
        stf_dur_l.append(float(g.stf_dur))
        stf_centroid_l.append(float(g.stf_centroid))
        stf_complex_l.append(float(g.stf_complex))
        stf_mask_l.append(bool(g.stf_valid))
        src_depth_l.append(float(g.src_depth))
        src_clvd_l.append(float(g.src_clvd))
        src_iso_l.append(float(g.src_iso))
        src_mask_l.append(bool(g.src_valid))

    stf_mask = np.array(stf_mask_l, dtype=bool)

    def _safe_log10(arr, fallback=0.0):
        """log10 where valid, fallback elsewhere (avoids log10(NaN/0))."""
        out = np.full(len(arr), fallback, dtype=np.float32)
        a = np.array(arr, dtype=np.float64)
        valid = stf_mask & np.isfinite(a) & (a > 0)
        out[valid] = np.log10(a[valid]).astype(np.float32)
        return out

    def _safe_clip(arr, lo, hi, fallback=0.0):
        out = np.full(len(arr), fallback, dtype=np.float32)
        a = np.array(arr, dtype=np.float64)
        valid = stf_mask & np.isfinite(a)
        out[valid] = np.clip(a[valid], lo, hi).astype(np.float32)
        return out

    log_fc = _safe_log10(stf_fc_l, fallback=0.0)           # ~[−1, 1.5]
    n_fall = _safe_clip(stf_n_l, -2.0, 8.0, fallback=0.0)  # amplitude slope
    log_dur = _safe_log10(stf_dur_l, fallback=0.0)          # ~[−2, 1.5]
    log_cen = _safe_log10(stf_centroid_l, fallback=0.0)     # ~[−1, 1.5]
    cplx = _safe_clip(stf_complex_l, 0.0, 1.0, fallback=0.5)

    # stf_params: (B, 5) — [log_fc, n_falloff, log_dur, log_centroid, complexity]
    stf_params = np.stack([log_fc, n_fall, log_dur, log_cen, cplx], axis=1)

    # src_params: (B, 3) — [log10_depth_km, clvd_frac, iso_frac]
    src_mask = np.array(src_mask_l, dtype=bool)

    def _safe_direct(arr, lo, hi, fallback=0.0):
        out = np.full(len(arr), fallback, dtype=np.float32)
        a = np.array(arr, dtype=np.float64)
        valid = src_mask & np.isfinite(a)
        out[valid] = np.clip(a[valid], lo, hi).astype(np.float32)
        return out

    s_depth = _safe_direct(src_depth_l, -2.0, 3.0, fallback=0.0)  # log10(km): -2..3
    s_clvd = _safe_direct(src_clvd_l, 0.0, 1.0, fallback=0.0)
    s_iso = _safe_direct(src_iso_l, 0.0, 1.0, fallback=0.0)
    src_params = np.stack([s_depth, s_clvd, s_iso], axis=1)

    return {
        "x": torch.cat(xs, 0),
        "edge_index": torch.cat(edge_indices, 1),
        "edge_attr": torch.cat(edge_attrs, 0),
        "y": torch.tensor(ys, dtype=torch.long),
        "node_p": torch.cat(node_ps, 0),
        "node_mask": torch.cat(node_masks, 0),
        "node_amp": torch.cat(node_amps, 0),
        "node_picks": torch.cat(node_picks_l, 0),
        "node_pick_mask": torch.cat(node_pick_masks_l, 0),
        "mag": torch.tensor(mags, dtype=torch.float32),
        "mag_mask": torch.tensor(mag_masks, dtype=torch.bool),
        "batch": torch.cat(batch_idx, 0),
        "num_graphs": len(batch),
        "stf_params": torch.from_numpy(stf_params),
        "stf_mask": torch.tensor(stf_mask_l, dtype=torch.bool),
        "src_params": torch.from_numpy(src_params),
        "src_mask": torch.tensor(src_mask_l, dtype=torch.bool),
    }


# ---------------------------------------------------------------------------
# Evaluation loading (graphs + metadata)
# ---------------------------------------------------------------------------

def load_graphs_with_meta(dataset_dir: str, T: int,
                           edge_features: Optional[List[str]] = None,
                           node_normalizer: str = DEFAULT_NODE_NORMALIZER,
                           cache: bool = True,
                           # backward compat
                           use_coherence: bool = False):
    """Load all graphs with per-event metadata for evaluation scripts."""
    if edge_features is None:
        edge_features = (["geodesic", "coherence_cc"] if use_coherence
                         else DEFAULT_EDGE_FEATURES)

    cache_dir = os.path.join(dataset_dir, _CACHE_DIR_NAME) if cache else None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)

    cat_path = os.path.join(dataset_dir, "catalog.jsonl")
    catalog: Dict[str, dict] = {}
    with open(cat_path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                lab = json.loads(line)
                catalog[lab["event_id"]] = lab

    graphs, metas = [], []
    for p in sorted(glob.glob(os.path.join(dataset_dir, "event_*.npz"))):
        lab = catalog.get(_eid_from_path(p))
        if lab is None:
            continue
        g = _build_one_cached(
            (p, lab, T, edge_features, node_normalizer, cache_dir))
        if g is None:
            continue
        stf = lab.get("stf", {}) or {}
        fres = stf.get("fres", stf.get("res_fres", None))
        graphs.append(g)
        metas.append({
            "event_class": lab.get("event_class", "NOISE"),
            "y": CLASS_TO_IDX.get(lab.get("event_class", "NOISE"), 0),
            "snr": lab.get("snr_db"),
            "mag": lab.get("magnitude"),
            "depth": lab.get("depth_m"),
            "nsta": len(lab.get("stations", [])),
            "fres": fres,
        })
    if not graphs:
        raise SystemExit(f"No valid graphs in {dataset_dir}")
    return graphs, metas