#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dlf_lf_waveform_generator.py
============================

Domain-randomisierter Generator synthetischer Wellenformen fuer
volkanotektonische (VT), niederfrequente (LF) und tief-niederfrequente
(DLF) Erdbeben - gedacht als Trainingsdaten-Fabrik (z.B. fuer einen
LF-getunten Picker oder einen GNN-Associator).

Physikalisches Modell
----------------------
Die Wellenausbreitung wird ueber vorberechnete Greensche Funktionen aus
Pyrocko-GF (Fomosto) berechnet. Als Backend dient

  * QSEIS  -> geschichteter viskoelastischer Halbraum, lokal/regional,
              passend fuer DLF-Distanzen (10-40 km Tiefe, lokale Stationen)
  * QSSP   -> geschichtete sphaerische Erde (Normalmoden), sehr tiefe
              Frequenzen / VLP / groessere Distanzen

WICHTIGER VORBEHALT (kinematisches Quellmodell):
QSEIS/QSSP loesen *lineare elastische Ausbreitung* eines Punkt-
Momententensors. Den niederfrequenten Charakter erzeugen wir kinematisch
ueber (a) eine lange/langsame Source-Time-Function und (b) die
ResonatorSTF  f(t)=exp(-t/tau)*sin(2*pi*f*t)  als Ersatzmodell der
Fluid-Riss-Resonanz. Es ist KEINE gekoppelte Fluid-Festkoerper-Physik.
Die Synthetik ist genau so realistisch wie die hier gewaehlten Bereiche
fuer tau, f_res, Q und Momententensor. Das ist der bewusste
domain-randomisierte Hedge gegen die (umstrittene) reale Quellphysik.

Voraussetzungen
---------------
  pip install pyrocko numpy
  + ein GF-Store, gebaut mit fomosto (qseis bzw. qssp). Beispiel-Workflow:
      fomosto init qseis.2006 my_dlf_store
      # earthmodel.nd (Vp,Vs,rho,qp,qs) und config (sampling, Distanz-/
      # Tiefenraster, Frequenzband) anpassen, dann
      fomosto build my_dlf_store
  Alternativ einen fertigen regionalen Store ueber --download-store ziehen
  (nur zur Demonstration; fuer echte DLF-Arbeit lokalen Store bauen).

Aufruf
------
  python dlf_lf_waveform_generator.py \
      --store-id my_dlf_store --store-superdir ./gf_stores \
      --n-events 500 --out ./synthetic_dataset --seed 42

Ausgabe
-------
  <out>/event_<id>.npz   : data (n_channels x n_samples), float32
                           + channel-codes, station-meta, dt
  <out>/catalog.jsonl    : ein JSON-Objekt je Event mit allen Labels
                           (Klasse, Tiefe, MT, STF-Parameter, SNR,
                            P/S-Ankunftszeiten je Station)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from dataclasses import dataclass, field, asdict
from typing import List, Tuple, Dict, Any

import numpy as np

# Pyrocko-Importe werden erst in main() benoetigt; so bleibt das Modul
# import-/syntax-pruefbar, auch wenn Pyrocko (noch) nicht installiert ist.

KM = 1.0e3


# --------------------------------------------------------------------------
# Konfiguration des Parameterraums (hier "drehen" fuer mehr/weniger Breite)
# --------------------------------------------------------------------------
@dataclass
class GenConfig:
    # Referenz-Quellort (lokales Cartesisches System haengt hieran)
    lat0: float = 50.40           # ~ Laacher See
    lon0: float = 7.27

    # Eventklassen + relative Haeufigkeit
    class_weights: Dict[str, float] = field(default_factory=lambda: {
        "VT": 0.34,        # impulsiv, breitbandig
        "LF": 0.22,        # flach-niederfrequent, resonant
        "DLF": 0.30,       # tief-niederfrequent (10-40 km)
        "HYBRID": 0.14,    # bruchhafter Trigger + Resonanz (Woods et al.)
    })

    # Tiefenbereiche je Klasse [m]
    depth_ranges: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "VT":    (1.0 * KM, 12.0 * KM),
        "LF":    (0.5 * KM,  5.0 * KM),
        "DLF":   (10.0 * KM, 42.0 * KM),
        "HYBRID": (8.0 * KM, 40.0 * KM),
    })

    # Magnitudenbereich (DLF/LF sind klein: ML < 2)
    mag_ranges: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "VT":    (0.5, 3.0),
        "LF":    (-0.5, 1.8),
        "DLF":   (-0.5, 2.0),
        "HYBRID": (0.0, 2.0),
    })

    # Source-Time-Function-Bereiche
    vt_duration_s: Tuple[float, float] = (0.05, 0.6)     # kurz/impulsiv
    # ResonatorSTF: tau = Abklingzeit ("duration"), fres = Resonanzfrequenz.
    # fres-Bereich orientiert an der fc-Tiefen-Beobachtung (~2 Hz @10 km
    # bis ~8 Hz @40 km bei Hensch et al. 2019); LF flacher -> tiefer.
    lf_fres_hz: Tuple[float, float] = (0.4, 3.0)
    lf_tau_s: Tuple[float, float] = (2.0, 14.0)
    dlf_fres_hz: Tuple[float, float] = (1.0, 8.0)
    dlf_tau_s: Tuple[float, float] = (1.5, 10.0)
    trigger_duration_s: Tuple[float, float] = (0.05, 0.3)  # bruchhafter Onset
    trigger_moment_ratio: Tuple[float, float] = (0.05, 0.4)  # Anteil des Triggers

    # Momententensor-Zusammensetzung (DC/CLVD/ISO-Anteile)
    # VT: ~ reine DC; DLF/LF: dominante DC + etwas CLVD/ISO (Hensch et al.)
    clvd_frac: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "VT":    (0.0, 0.10),
        "LF":    (0.0, 0.30),
        "DLF":   (0.0, 0.35),
        "HYBRID": (0.0, 0.30),
    })
    iso_frac: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "VT":    (0.0, 0.05),
        "LF":    (0.0, 0.15),
        "DLF":   (0.0, 0.15),
        "HYBRID": (0.0, 0.12),
    })
    # Normalfaulting-Bias fuer DLF/LF (Hensch et al.: Abschiebungs-Komponente)
    normal_faulting_bias: Tuple[str, ...] = ("DLF", "LF", "HYBRID")

    # Netzwerkgeometrie
    n_stations: Tuple[int, int] = (4, 30)         # zufaellige Stationszahl
    dist_range_m: Tuple[float, float] = (3.0 * KM, 120.0 * KM)

    # Aufzeichnungsparameter
    quantity: str = "velocity"                    # "velocity" | "displacement"
    channels: str = "ZNE"
    window_s: float = 90.0                        # Laenge des Ausgabefensters
    pre_p_s: float = 5.0                          # (DEPRECATED - siehe onset_frac_range)
    bandpass: Tuple[float, float] | None = (0.2, 20.0)  # (flo, fhi) Hz oder None

    # Onset-Randomisierung: P-Onset zufaellig im Fenster platzieren
    # (anstatt immer bei pre_p_s = 5s = 5.5% der Fensterlaenge).
    # Wert = Position der ersten P als Bruchteil der Fensterlaenge.
    # (0.1, 0.8) erlaubt Onset zwischen 10% und 80% -- Vorlauf fuer Rauschen
    # *vor* der P und Platz fuer S-Phase + Coda *nach* der P.
    # Warum noetig: ohne Randomisierung sitzt der Onset im Training immer am
    # gleichen Sample (~5%); auf Echtdaten im Schiebefenster verteilen sich
    # echte Events gleichmaessig ueber das Fenster -> Verteilungs-Shift.
    onset_frac_range: Tuple[float, float] = (0.10, 0.80)

    # Rauschen / SNR
    snr_db_range: Tuple[float, float] = (-3.0, 25.0)  # breit -> auch "unsichtbar"
    noise_color_exponent: float = 1.0  # 0=weiss, ~1=rot (1/f), naeher an Bodenrauschen

    # Echtes Hintergrundrauschen (optional)
    # Pfad zu einem Verzeichnis mit .npz-Dateien, jede enthaelt ein Array
    # 'noise' der Form (n_channels, n_samples) auf der gleichen Abtastrate.
    # Solche Dateien erzeugt man z.B. mit:
    #   python extract_noise.py --sds-root /data/sds --inventory "*.xml" \
    #       --out-dir ./noise_pool --target-sps 40
    # Wenn real_noise_dir gesetzt und Dateien vorhanden sind, wird das 1/f-
    # Modell durch zufaellig gezogene echte Ausschnitte ersetzt.
    # Mit real_noise_prob kann man mischen (0.0=nur synthetisch, 1.0=immer echt).
    real_noise_dir: str | None = None
    real_noise_prob: float = 0.95  # 95% echtes Rauschen, 5% synthetisch


# --------------------------------------------------------------------------
# Momententensor-Komposition: DC + CLVD + ISO im Hauptachsensystem der DC
# --------------------------------------------------------------------------
def composite_moment_tensor(pmt, strike, dip, rake, M0, f_clvd, f_iso,
                            clvd_on_t=True):
    """Baue einen Momententensor mit kontrollierten DC/CLVD/ISO-Anteilen.

    Idee: Aus strike/dip/rake das DC-Hauptachsensystem (Eigenvektoren)
    bestimmen, darin Eigenwert-Templates fuer DC, CLVD und ISO mischen,
    zurueckrotieren, auf Skalarmoment M0 normieren.
    """
    f_clvd = float(np.clip(f_clvd, 0.0, 0.95))
    f_iso = float(np.clip(f_iso, 0.0, 0.95))
    f_dc = max(1.0 - f_clvd - f_iso, 1e-3)

    mt_dc = pmt.MomentTensor(strike=strike, dip=dip, rake=rake)
    M = mt_dc.m()                              # 3x3 in North-East-Down
    _, evecs = np.linalg.eigh(M)               # aufsteigende Eigenwerte
    # Eigenwert-Templates (aufsteigend sortiert), je Frobenius-normiert
    dc = np.array([-1.0, 0.0, 1.0]) / np.sqrt(2.0)
    iso = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    if clvd_on_t:                              # +2 auf der T-Achse (max)
        clvd = np.array([-1.0, -1.0, 2.0]) / np.sqrt(6.0)
    else:                                      # -2 auf der P-Achse (min)
        clvd = np.array([-2.0, 1.0, 1.0]) / np.sqrt(6.0)

    lam = f_dc * dc + f_clvd * clvd + f_iso * iso
    Mnew = evecs @ np.diag(lam) @ evecs.T

    sm = pmt.MomentTensor(m=Mnew).scalar_moment()
    if sm > 0:
        Mnew = Mnew * (M0 / sm)
    return pmt.MomentTensor(m=Mnew)


def sample_orientation(rng, event_class, cfg):
    """Strike/Dip/Rake; fuer DLF/LF mit Bias zu Abschiebungen (rake ~ -90)."""
    strike = rng.uniform(0.0, 360.0)
    if event_class in cfg.normal_faulting_bias:
        dip = rng.uniform(35.0, 70.0)
        rake = rng.normalvariate(-90.0, 20.0)
    else:
        dip = rng.uniform(0.0, 90.0)
        rake = rng.uniform(-180.0, 180.0)
    return strike, dip, float(np.clip(rake, -180.0, 180.0))


# --------------------------------------------------------------------------
# Source-Time-Functions je Eventklasse
# --------------------------------------------------------------------------
def _stf_multimode_resonator(rng, n_modes, fres_base, tau_base, dt=0.05):
    """Multi-Mode-Resonator: Summe gedaempfter Sinusoide.

    Echte fluidgefuellte Risse resonieren in einer Mode-Reihe, nicht in einer
    einzelnen Frequenz. Diese STF naehert das ueber n_modes Harmonische mit
    randomisierten Amplituden -- physikalisch naeher an Chouet-artigen
    Crack-Modellen als die Einzel-Resonator-STF.
    """
    # Modenfrequenzen: Grundmode + leicht zufaellige Harmonische
    freqs = [fres_base * (k + 1) * rng.uniform(0.9, 1.1)
             for k in range(n_modes)]
    # Daempfungszeiten: hoehere Moden klingen schneller ab
    taus = [tau_base / (k * 0.4 + 1.0) for k in range(n_modes)]
    amps = [1.0] + [rng.uniform(0.2, 0.6) for _ in range(n_modes - 1)]
    # Phasen leicht zufaellig
    phases = [rng.uniform(0, 0.3 * np.pi) for _ in range(n_modes)]

    t = np.arange(0, 4 * max(taus), dt)
    y = np.zeros_like(t)
    for f, tau, A, phi in zip(freqs, taus, amps, phases):
        y += A * np.exp(-t / tau) * np.sin(2 * np.pi * f * t + phi)
    return y.astype(np.float32), dt, dict(freqs=freqs, taus=taus,
                                          amps=amps, n_modes=n_modes)


def _stf_multi_subevent(rng, n_sub, fres, tau, dt=0.05):
    """Verzettelte Multi-Subevent-Sequenz: n_sub kleine Resonator-Pulse mit
    zufaelligen Verzoegerungen. Repraesentiert das oft beobachtete Cluster-
    verhalten von DLF-Events -- genau der Fall, an dem step-funktionsbasierte
    Inversionen scheitern (Hensch et al.)
    """
    delays = sorted(rng.uniform(0, 6.0) for _ in range(n_sub))
    amps = [rng.uniform(0.4, 1.0) for _ in range(n_sub)]
    t = np.arange(0, max(delays) + 4 * tau, dt)
    y = np.zeros_like(t)
    for d, A in zip(delays, amps):
        local = np.where(t >= d, A * np.exp(-(t - d) / tau)
                                  * np.sin(2 * np.pi * fres * (t - d)), 0.0)
        y += local
    return y.astype(np.float32), dt, dict(delays=delays, amps=amps,
                                          n_sub=n_sub, fres=fres, tau=tau)


# Verteilung ueber STF-Familien je Eventklasse.
# Werte sind Wahrscheinlichkeiten, summe = 1.0.
STF_MIX = {
    "VT": {
        "triangular":      0.20,   # einfach impulsiv
        "half_sinusoid":   0.30,   # glatt impulsiv (haeufig in finite-fault)
        "yoffe":           0.40,   # dynamisch-konsistent (Brune-Pendant)
        "boxcar":          0.10,   # langes, konstantes Slip-Fenster
    },
    "LF": {
        "resonator":       0.35,   # Einzel-Mode-Resonanz
        "multimode":       0.30,   # Mehrere Resonanzmoden
        "tremor":          0.20,   # Gauss-moduliert (Wave-Paket)
        "boxcar":          0.15,   # tremor-artiges Plateau
    },
    "DLF": {
        "resonator":       0.30,
        "multimode":       0.30,
        "multi_subevent":  0.25,   # Cluster aus Sub-Events
        "tremor":          0.15,
    },
    "HYBRID": {
        # HYBRID-STF = Trigger + diese hier (Resonanz/Verzoegerung)
        "resonator":       0.40,
        "multimode":       0.35,
        "multi_subevent":  0.25,
    },
}


def sample_stf(gf, rng, event_class, cfg):
    """Liefert (stf, params) aus der STF-Familien-Verteilung der Eventklasse.

    Domain-Randomisierung ueber STF-Familien:
    statt eine feste STF pro Klasse zu nutzen, ziehen wir aus einer Mischung
    physikalisch plausibler Familien. Das macht das Netz robust gegen die
    (unbekannte) tatsaechliche Quellfunktion.
    """
    mix = STF_MIX[event_class]
    families = list(mix.keys())
    weights = np.array([mix[f] for f in families])
    weights /= weights.sum()
    family = families[rng_choice_idx(rng, weights)]

    # Pyrocko-Built-ins
    if family == "triangular":
        dur = rng.uniform(*cfg.vt_duration_s)
        return gf.TriangularSTF(duration=dur), {"stf": "triangular",
                                                 "duration": dur}
    if family == "half_sinusoid":
        dur = rng.uniform(*cfg.vt_duration_s)
        return gf.HalfSinusoidSTF(duration=dur), {"stf": "half_sinusoid",
                                                   "duration": dur}
    if family == "yoffe":
        # RegularizedYoffeSTF: das *dynamisch konsistente* Pendant zum Brune-
        # Modell -- omega^-2-Spektrum, korrektes hochfrequentes Roll-off.
        # Die effective_duration ist proportional zur Eckfrequenz.
        dur = rng.uniform(0.1, 1.5)   # Eckfrequenz ~ 1/dur
        return gf.RegularizedYoffeSTF(effective_duration=dur), \
            {"stf": "yoffe", "effective_duration": dur}
    if family == "boxcar":
        # Langes konstantes Slip-Fenster -- LF-Tremor-artige Plateaus
        dur = rng.uniform(2.0, 15.0) if event_class != "VT" \
              else rng.uniform(0.1, 0.8)
        return gf.BoxcarSTF(duration=dur), {"stf": "boxcar",
                                             "duration": dur}
    if family == "tremor":
        # TremorSTF: Gauss-modulierter Sinus -- endliches Wave-Paket.
        # Weder rein impulsiv noch rein resonant.
        dur = rng.uniform(*cfg.lf_tau_s if event_class == "LF"
                          else cfg.dlf_tau_s)
        f = rng.uniform(*cfg.lf_fres_hz if event_class == "LF"
                        else cfg.dlf_fres_hz)
        return gf.TremorSTF(duration=dur, frequency=f), \
            {"stf": "tremor", "duration": dur, "frequency": f}

    # Klassische ResonatorSTF (Einzelmode)
    if family == "resonator":
        fres = rng.uniform(*cfg.lf_fres_hz if event_class == "LF"
                           else cfg.dlf_fres_hz)
        tau = rng.uniform(*cfg.lf_tau_s if event_class == "LF"
                          else cfg.dlf_tau_s)
        return gf.ResonatorSTF(duration=tau, frequency=fres), \
            {"stf": "resonator", "tau": tau, "fres": fres}

    # Eigene STFs ueber MultiTriangleSTF als Universal-Eimer
    if family == "multimode":
        fres = rng.uniform(*cfg.lf_fres_hz if event_class == "LF"
                           else cfg.dlf_fres_hz)
        tau = rng.uniform(*cfg.lf_tau_s if event_class == "LF"
                          else cfg.dlf_tau_s)
        n_modes = int(rng.randint(2, 5))
        amps, dt, info = _stf_multimode_resonator(rng, n_modes, fres, tau)
        return gf.MultiTriangleSTF(deltat=dt, amplitudes=amps), \
            {"stf": "multimode", **info}

    if family == "multi_subevent":
        fres = rng.uniform(*cfg.dlf_fres_hz)
        tau = rng.uniform(1.0, 4.0)
        n_sub = int(rng.randint(2, 5))
        amps, dt, info = _stf_multi_subevent(rng, n_sub, fres, tau)
        return gf.MultiTriangleSTF(deltat=dt, amplitudes=amps), \
            {"stf": "multi_subevent", **info}

    raise ValueError(f"unbekannte STF-Familie: {family!r}")


def rng_choice_idx(rng, weights):
    """Index-Auswahl aus normierten Gewichten -- kompatibel mit _RNG."""
    r = rng.random()
    acc = 0.0
    for i, w in enumerate(weights):
        acc += float(w)
        if r <= acc:
            return i
    return len(weights) - 1


# --------------------------------------------------------------------------
# Stationsnetz / Targets
# --------------------------------------------------------------------------
def make_targets(gf, od, rng, cfg, store_id):
    n = rng.randint(*cfg.n_stations)
    targets, meta = [], []
    for i in range(n):
        dist = rng.uniform(*cfg.dist_range_m)
        az = rng.uniform(0.0, 360.0)
        north = dist * np.cos(np.deg2rad(az))
        east = dist * np.sin(np.deg2rad(az))
        lat, lon = od.ne_to_latlon(cfg.lat0, cfg.lon0, north, east)
        sta = "S%02d" % i
        meta.append({"sta": sta, "lat": float(lat), "lon": float(lon),
                     "dist_m": float(dist), "az_deg": float(az)})
        for cha in cfg.channels:
            targets.append(gf.Target(
                lat=float(lat), lon=float(lon),
                store_id=store_id,
                quantity=cfg.quantity,
                codes=("", sta, "", cha),
                interpolation="multilinear"))
    return targets, meta


# --------------------------------------------------------------------------
# Hilfen: Traces summieren (HYBRID), Rauschen, SNR
# --------------------------------------------------------------------------
def sum_traces(traces_a, traces_b):
    """Komponentenweise Summe zweier Trace-Listen (gleiche nslc, gleiche dt)."""
    idx = {tr.nslc_id: tr for tr in traces_b}
    out = []
    for tr in traces_a:
        t = tr.copy()
        if tr.nslc_id in idx:
            t.add(idx[tr.nslc_id])   # zeitlich ausgerichtete Addition
        out.append(t)
    return out


# --------------------------------------------------------------------------
# Echter Rausch-Pool (optional)
# --------------------------------------------------------------------------
class RealNoisePool:
    """Laed .npz-Rauchdateien (Feld 'noise', Form (C, N)) in einen In-Memory-
    Pool und liefert auf Anfrage zufaellige Ausschnitte der Laenge T.

    Jede Datei enthaelt eine Rauschaufzeichnung einer Station, z.B. erzeugt
    durch extract_noise.py. Pro Synthese-Trace wird ein Ausschnitt einer
    zufaelligen Rauchdatei gezogen und auf Einheits-RMS normiert, damit der
    SNR-Parameter weiterhin kontrolliert.
    """
    def __init__(self, noise_dir: str):
        self.snippets: list = []
        if not noise_dir or not os.path.isdir(noise_dir):
            return
        paths = glob.glob(os.path.join(noise_dir, "*.npz"))
        for p in paths:
            try:
                z = np.load(p)
                arr = z["noise"].astype(np.float32)
                if arr.ndim == 1:
                    arr = arr[np.newaxis, :]
                # Aufteilen in nicht-ueberlappende Bloecke (mind. 512 Samples)
                C, N = arr.shape
                if N >= 512:
                    self.snippets.append(arr)
            except Exception:
                continue
        if self.snippets:
            print(f"[noise] Pool: {len(self.snippets)} Rauchdateien geladen.")
        else:
            print(f"[noise] Warnung: keine gueltige .npz in {noise_dir}. "
                  "Falle auf synthetisches Rauschen zurueck.")

    def __bool__(self):
        return len(self.snippets) > 0

    def sample(self, T: int, rng) -> np.ndarray:
        """Gibt einen (T,)-Ausschnitt auf Einheits-RMS-Normierung zurueck."""
        arr = self.snippets[int(rng.g.integers(0, len(self.snippets)))]
        C, N = arr.shape
        ch = int(rng.g.integers(0, C))
        row = arr[ch]
        if N <= T:
            # zero-pad wenn Snippet zu kurz (kommt selten vor)
            out = np.zeros(T, dtype=np.float32)
            out[:N] = row
        else:
            start = int(rng.g.integers(0, N - T))
            out = row[start:start + T].copy()
        # auf Einheits-RMS normieren (SNR-Kontrolle bleibt beim Aufrufer)
        rms = float(np.sqrt(np.mean(out ** 2)))
        return out / rms if rms > 1e-9 else out


def colored_noise(n, dt, exponent, rng):
    """1/f**exponent-Rauschen (exponent=0 weiss, ~1 rot)."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=dt)
    scale = np.ones_like(freqs)
    nz = freqs > 0
    scale[nz] = 1.0 / np.power(freqs[nz], exponent / 2.0)
    noisy = np.fft.irfft(spec * scale, n=n)
    std = noisy.std()
    return noisy / std if std > 0 else noisy


def apply_noise_and_snr(traces, snr_db, exponent, p_window, rng,
                        noise_pool=None, real_noise_prob=0.7):
    """Setze Ziel-SNR. Rauschen kommt aus dem echten Pool (wenn vorhanden und
    Zufallsziehung erfolgreich) oder aus dem 1/f-Modell als Fallback.

    Echtes Rauschen ist heterogen, nicht-stationaer und enthaelt kulturelle
    Transienten -- genau das, was das Netz in Echtdaten antrifft. Das schliesst
    den Domain-Gap deutlich besser als stationaeres 1/f-Rauschen.
    """
    sig_vals = []
    for tr, (i0, i1) in zip(traces, p_window):
        seg = tr.ydata[i0:i1]
        if seg.size:
            sig_vals.append(np.sqrt(np.mean(seg ** 2)))
    sig_rms = np.median([s for s in sig_vals if s > 0]) if sig_vals else 0.0
    if sig_rms <= 0:
        sig_rms = 1.0
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))

    use_real = (noise_pool and len(noise_pool.snippets) > 0
                and rng.random() < real_noise_prob)
    for tr in traces:
        n = tr.ydata.size
        if use_real:
            nz = noise_pool.sample(n, rng)
        else:
            nz = colored_noise(n, tr.deltat, exponent, rng)
        tr.set_ydata((tr.ydata + target_noise_rms * nz).astype(np.float32))
    return traces


# --------------------------------------------------------------------------
# Ein Event erzeugen
# --------------------------------------------------------------------------
def pick_phase_time(store, depth, dist):
    """Erste P- und (falls vorhanden) S-Ankunft relativ zur Quellzeit."""
    tP = tS = None
    for key in ("first(p|P)", "p", "P", "begin"):
        try:
            tP = store.t(key, (depth, dist))
            if tP is not None:
                break
        except Exception:
            continue
    for key in ("first(s|S)", "s", "S"):
        try:
            tS = store.t(key, (depth, dist))
            if tS is not None:
                break
        except Exception:
            continue
    return tP, tS


def generate_event(gf, pmt, od, trace, engine, store, store_id,
                   cfg, rng, event_id, noise_pool=None):
    # 1) Klasse, Geometrie, Magnitude, MT
    classes = list(cfg.class_weights.keys())
    weights = np.array([cfg.class_weights[c] for c in classes], float)
    weights /= weights.sum()
    ev_class = rng_choice(rng, classes, weights)

    dmin, dmax = cfg.depth_ranges[ev_class]
    depth = rng.uniform(dmin, dmax)
    mag = rng.uniform(*cfg.mag_ranges[ev_class])
    M0 = pmt.magnitude_to_moment(mag)

    strike, dip, rake = sample_orientation(rng, ev_class, cfg)
    f_clvd = rng.uniform(*cfg.clvd_frac[ev_class])
    f_iso = rng.uniform(*cfg.iso_frac[ev_class])
    mt = composite_moment_tensor(pmt, strike, dip, rake, M0, f_clvd, f_iso,
                                 clvd_on_t=bool(rng.random() < 0.5))
    mnn, mee, mdd, mne, mnd, med = mt.m6()

    # 2) Targets
    targets, sta_meta = make_targets(gf, od, rng, cfg, store_id)

    # 3) Source(s) bauen + prozessieren
    stf, stf_params = sample_stf(gf, rng, ev_class, cfg)

    def build_source(m6, stf_, moment_scale=1.0):
        a, b, c, d, e, f = [v * moment_scale for v in m6]
        return gf.MTSource(lat=cfg.lat0, lon=cfg.lon0, depth=depth,
                           mnn=a, mee=b, mdd=c, mne=d, mnd=e, med=f,
                           stf=stf_, stf_mode="post")

    if ev_class == "HYBRID":
        # Bruchhafter Trigger (kurze STF) + Resonanz (ResonatorSTF), summiert.
        ratio = rng.uniform(*cfg.trigger_moment_ratio)
        tdur = rng.uniform(*cfg.trigger_duration_s)
        # Trigger leicht diversifiziert: Triangular oder HalfSinusoid
        # (beides impulsiv, kein qualitativer Unterschied bei kurzen Dauern)
        if rng.random() < 0.5:
            trig_stf = gf.TriangularSTF(duration=tdur)
            trig_name = "triangular"
        else:
            trig_stf = gf.HalfSinusoidSTF(duration=tdur)
            trig_name = "half_sinusoid"
        src_trig = build_source(mt.m6(), trig_stf, moment_scale=ratio)
        src_res = build_source(mt.m6(), stf, moment_scale=(1.0 - ratio))
        tr_trig = engine.process(src_trig, targets).pyrocko_traces()
        tr_res = engine.process(src_res, targets).pyrocko_traces()
        traces = sum_traces(tr_trig, tr_res)
        stf_params = {"stf": "hybrid", "trigger_stf": trig_name,
                      "trigger_duration": tdur,
                      "trigger_ratio": ratio, **{f"res_{k}": v
                                                  for k, v in stf_params.items()}}
        source_ref = src_res
    else:
        source_ref = build_source(mt.m6(), stf)
        traces = engine.process(source_ref, targets).pyrocko_traces()

    # 4) Ankunftszeiten je Station (Labels) + Trim-Fenster bestimmen
    sta_phase = {}
    first_p = np.inf
    for m in sta_meta:
        d = np.hypot(*od.latlon_to_ne(cfg.lat0, cfg.lon0, m["lat"], m["lon"]))
        tP, tS = pick_phase_time(store, depth, float(d))
        sta_phase[m["sta"]] = {"tP": _f(tP), "tS": _f(tS), "dist_m": m["dist_m"]}
        if tP is not None:
            first_p = min(first_p, tP)
    if not np.isfinite(first_p):
        first_p = 0.0

    # 5) Optional bandpass, dann auf gemeinsames Fenster trimmen
    # Onset-Randomisierung: zufaellige Position der ersten P im Fenster.
    # Wichtig fuer die Detektion: im Schiebefenster ueber Echtdaten landet
    # ein Event je nach Phasenlage irgendwo im Fenster -- das Netz darf
    # nicht implizit auf eine feste Position trainiert sein.
    onset_frac = rng.uniform(*cfg.onset_frac_range)
    t_start = first_p - onset_frac * cfg.window_s
    t_end = t_start + cfg.window_s
    p_windows = []
    for tr in traces:
        if cfg.bandpass is not None:
            # Filterecken an die Store-Abtastrate anpassen: die Oberkante muss
            # strikt unter Nyquist (= 0.5/dt) liegen, sonst wirft scipy
            # "0 < Wn < 1". Stores mit 40 Hz -> Nyquist 20 Hz usw.
            nyq = 0.5 / tr.deltat
            flo = max(cfg.bandpass[0], 1.0e-4)
            fhi = min(cfg.bandpass[1], 0.9 * nyq)
            if flo < fhi:
                tr.bandpass(4, flo, fhi)
            elif flo < nyq:
                tr.highpass(4, flo)   # Oberband entfaellt -> nur Hochpass
        tr.chop(tr.tmin + max(0.0, t_start - tr.tmin),
                tr.tmin + max(0.0, t_end - tr.tmin), inplace=True,
                want_incomplete=True)
        # Index-Fenster fuer SNR-Schaetzung (ganzes Fenster ist ok)
        p_windows.append((0, tr.ydata.size))

    # 6) Rauschen / SNR
    snr_db = rng.uniform(*cfg.snr_db_range)
    traces = apply_noise_and_snr(traces, snr_db, cfg.noise_color_exponent,
                                 p_windows, rng,
                                 noise_pool=noise_pool,
                                 real_noise_prob=cfg.real_noise_prob)

    # 7) In Array packen (n_channels x n_samples, auf min. Laenge geschnitten)
    if not traces:
        return None
    nmin = min(tr.ydata.size for tr in traces)
    data = np.stack([tr.ydata[:nmin].astype(np.float32) for tr in traces], axis=0)
    chan_codes = [".".join(tr.nslc_id) for tr in traces]
    dt = traces[0].deltat

    label = {
        "event_id": event_id,
        "event_class": ev_class,
        "is_kinematic_resonance": ev_class in ("LF", "DLF", "HYBRID"),
        "depth_m": float(depth),
        "magnitude": float(mag),
        "scalar_moment_Nm": float(M0),
        "strike": float(strike), "dip": float(dip), "rake": float(rake),
        "clvd_frac": float(f_clvd), "iso_frac": float(f_iso),
        "stf": stf_params,
        "snr_db": float(snr_db),
        "bandpass_hz": cfg.bandpass,
        "quantity": cfg.quantity,
        "dt_s": float(dt),
        "n_channels": int(data.shape[0]),
        "n_samples": int(data.shape[1]),
        "t_start_rel_source_s": float(t_start),
        "onset_frac": float(onset_frac),
        "stations": sta_meta,
        "phases_rel_source_s": sta_phase,
        "channel_codes": chan_codes,
    }
    return data, chan_codes, sta_meta, dt, label


# kleine Helfer ----------------------------------------------------------------
def _f(x):
    return None if x is None else float(x)


def rng_choice(rng, items, weights):
    r = rng.random()
    acc = 0.0
    for it, w in zip(items, weights):
        acc += w
        if r <= acc:
            return it
    return items[-1]


# --------------------------------------------------------------------------
# Dataset-Schleife
# --------------------------------------------------------------------------
def generate_dataset(cfg, store_id, store_superdir, n_events, out_dir,
                     seed=0, download_store=False, download_site="pyrocko"):
    # Pyrocko erst hier importieren
    from pyrocko import gf, trace
    from pyrocko import moment_tensor as pmt
    from pyrocko import orthodrome as od

    os.makedirs(out_dir, exist_ok=True)

    superdirs = [store_superdir]
    if download_store:
        target_dir = os.path.join(store_superdir, store_id)
        if not os.path.exists(target_dir):
            os.makedirs(store_superdir, exist_ok=True)
            print(f"[info] lade GF-Store '{store_id}' von '{download_site}' ...")
            gf.ws.download_gf_store(site=download_site, store_id=store_id,
                                    quiet=False, path=store_superdir)

    engine = gf.LocalEngine(store_superdirs=superdirs)
    store = engine.get_store(store_id)

    # Echten Rausch-Pool laden (falls konfiguriert)
    noise_pool = RealNoisePool(cfg.real_noise_dir) if cfg.real_noise_dir else None

    rng = np.random.default_rng(seed)
    # eigener kleiner RNG-Wrapper mit .uniform/.random/.randint/.standard_normal/.normalvariate
    rw = _RNG(rng)

    catalog_path = os.path.join(out_dir, "catalog.jsonl")
    n_ok = 0
    with open(catalog_path, "w") as cat:
        for i in range(n_events):
            eid = f"{i:06d}"
            try:
                res = generate_event(gf, pmt, od, trace, engine, store,
                                     store_id, cfg, rw, eid,
                                     noise_pool=noise_pool)
            except Exception as exc:  # robust gegen einzelne Ausfaelle
                print(f"[warn] Event {eid} fehlgeschlagen: {exc}")
                continue
            if res is None:
                continue
            data, chan_codes, sta_meta, dt, label = res
            np.savez_compressed(
                os.path.join(out_dir, f"event_{eid}.npz"),
                data=data,
                channel_codes=np.array(chan_codes),
                dt=np.float32(dt),
                event_class=label["event_class"])
            cat.write(json.dumps(label) + "\n")
            n_ok += 1
            if (i + 1) % 25 == 0:
                print(f"[info] {i + 1}/{n_events} erzeugt ({n_ok} ok)")

    # Konfiguration mitschreiben (Reproduzierbarkeit)
    with open(os.path.join(out_dir, "gen_config.json"), "w") as fh:
        json.dump({"config": asdict(cfg), "seed": seed,
                   "store_id": store_id, "n_events": n_events,
                   "n_ok": n_ok}, fh, indent=2)
    print(f"[done] {n_ok}/{n_events} Events -> {out_dir}")
    return n_ok


class _RNG:
    """Adapter, damit numpy.Generator wie random.Random aussieht."""
    def __init__(self, gen):
        self.g = gen

    def uniform(self, a, b):
        return float(self.g.uniform(a, b))

    def random(self):
        return float(self.g.random())

    def randint(self, a, b):
        return int(self.g.integers(a, b + 1))

    def standard_normal(self, n):
        return self.g.standard_normal(n)

    def normalvariate(self, mu, sigma):
        return float(self.g.normal(mu, sigma))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Domain-randomisierter DLF/LF/VT-Wellenformgenerator "
                    "(Pyrocko-GF, QSEIS/QSSP).")
    p.add_argument("--store-id", required=True,
                   help="Fomosto-Store-ID (mit qseis oder qssp gebaut).")
    p.add_argument("--store-superdir", default="./gf_stores",
                   help="Verzeichnis, das den Store enthaelt.")
    p.add_argument("--n-events", type=int, default=200)
    p.add_argument("--out", default="./synthetic_dataset")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--download-store", action="store_true",
                   help="Store via gf.ws herunterladen (nur Demo).")
    p.add_argument("--download-site", default="pyrocko")
    p.add_argument("--lat0", type=float, default=None)
    p.add_argument("--lon0", type=float, default=None)
    p.add_argument("--quantity", choices=["velocity", "displacement"],
                   default=None)
    p.add_argument("--window-s", type=float, default=None)
    p.add_argument("--real-noise-dir", default=None,
                   help="Verzeichnis mit echten Rausch-.npz (Feld 'noise'). "
                        "Erzeugt z.B. mit extract_noise.py.")
    p.add_argument("--real-noise-prob", type=float, default=0.95,
                   help="Wahrscheinlichkeit fuer echtes vs. synthetisches "
                        "Rauschen pro Event (0=immer synthetisch, 1=immer echt).")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = GenConfig()
    if args.lat0 is not None:
        cfg.lat0 = args.lat0
    if args.lon0 is not None:
        cfg.lon0 = args.lon0
    if args.quantity is not None:
        cfg.quantity = args.quantity
    if args.window_s is not None:
        cfg.window_s = args.window_s
    if args.real_noise_dir is not None:
        cfg.real_noise_dir = args.real_noise_dir
    cfg.real_noise_prob = args.real_noise_prob

    generate_dataset(
        cfg=cfg,
        store_id=args.store_id,
        store_superdir=args.store_superdir,
        n_events=args.n_events,
        out_dir=args.out,
        seed=args.seed,
        download_store=args.download_store,
        download_site=args.download_site)


if __name__ == "__main__":
    main()