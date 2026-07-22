"""Noise utilities: real-noise pool, synthetic noise generation, and noise extraction.

Merges the logic from the original generate_noise.py and extract_noise.py.
"""
from __future__ import annotations

import concurrent.futures
import csv
import glob
import json
import os
import re
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

try:
    from rich.console import Console
    from rich.progress import (
        Progress, BarColumn, TextColumn, TimeElapsedColumn,
        TimeRemainingColumn, MofNCompleteColumn, SpinnerColumn,
    )
    _RICH = True
    console = Console()
except ImportError:
    _RICH = False
    console = None  # type: ignore


# ---------------------------------------------------------------------------
# Active-signal window (for SNR normalisation reference — see
# apply_noise_and_snr below)
# ---------------------------------------------------------------------------

def active_signal_window(ydata: np.ndarray, energy_frac: float = 0.98,
                         margin_s: float = 1.0, dt: float = 1.0) -> Tuple[int, int]:
    """Return (i0, i1) bracketing the samples holding ``energy_frac`` of the
    trace's total squared-amplitude energy, plus a small margin.

    STF families here span a huge range of physical duration — a fraction of
    a second (brune_spectral, triangular) to tens of seconds (multimode,
    tremor). Using the full analysis window as the "signal" reference for
    SNR normalisation dilutes short pulses far more than long, ringing ones,
    so the same nominal snr_db ends up producing very different amounts of
    audible noise depending on which STF family fired. Bracketing the actual
    energy-carrying samples instead makes the SNR definition consistent
    across families, regardless of how impulsive or drawn-out the STF is.
    """
    n = ydata.size
    energy = ydata.astype(np.float64) ** 2
    total = float(energy.sum())
    if total <= 0.0 or n < 2:
        return 0, n
    cum = np.cumsum(energy)
    lo_frac = (1.0 - energy_frac) / 2.0
    hi_frac = 1.0 - lo_frac
    i0 = int(np.searchsorted(cum, lo_frac * total))
    i1 = int(np.searchsorted(cum, hi_frac * total)) + 1
    margin = int(round(margin_s / dt))
    i0 = max(0, i0 - margin)
    i1 = min(n, i1 + margin)
    if i1 <= i0:
        return 0, n
    return i0, i1


# ---------------------------------------------------------------------------
# Shared: coloured noise
# ---------------------------------------------------------------------------

def colored_noise(n: int, dt: float, exponent: float, rng,
                  bandpass: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """1/f**exponent coloured noise (0=white, ~1=pink/red), unit std.

    When ``bandpass=(flo, fhi)`` is given the spectrum is band-limited to
    ``[flo, fhi]`` Hz (fhi clamped to 0.9 * Nyquist).  The synthetic event
    waveforms are bandpassed with the same passband, so leaving the 1/f
    fallback full-band would hand the network an out-of-band spectral
    shortcut ("out-of-band energy ⇒ this is background") that has nothing to
    do with signal detection.
    """
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=dt)
    scale = np.ones_like(freqs)
    nz = freqs > 0
    scale[nz] = 1.0 / np.power(freqs[nz], exponent / 2.0)
    if bandpass is not None:
        nyq = 0.5 / dt
        flo = max(float(bandpass[0]), 0.0)
        fhi = min(float(bandpass[1]), 0.9 * nyq)
        if flo > 0.0:
            scale[freqs < flo] = 0.0
        if fhi > 0.0:
            scale[freqs > fhi] = 0.0
    noisy = np.fft.irfft(spec * scale, n=n)
    std = noisy.std()
    return (noisy / std if std > 0 else noisy).astype(np.float32)


# ---------------------------------------------------------------------------
# SDS archive writing (counterpart to extract_noise's SDS reading below) --
# shared by synthesis.generate_continuous_dataset (AP I) and
# inference.catalog's real-data-span caching (AP J), so both write archives
# in a format scripts/detect.py's SDS Client can read back unchanged.
# ---------------------------------------------------------------------------

SDS_CHANNEL_BAND = "HH"  # -> HHZ/HHN/HHE; matches channel_priority below


def write_sds_stream(traces, sds_root: str, network: str, start_time) -> None:
    """Write a list of obspy Traces into an SDS archive, splitting at UTC day
    boundaries (the SDS/miniSEED convention is one file per station/channel/day).

    ``traces`` must already have ``.stats.starttime`` set to the correct
    absolute time. ``start_time``/``network`` are accepted for signature
    symmetry with ``write_minimal_inventory`` but are read off each trace's
    own stats, not used directly here.
    """
    from obspy import UTCDateTime

    for tr in traces:
        t0 = tr.stats.starttime
        t1 = tr.stats.endtime
        day0 = UTCDateTime(t0.year, t0.month, t0.day)
        day = day0
        while day <= t1:
            day_end = day + 86400.0
            seg = tr.slice(max(t0, day), min(t1, day_end), nearest_sample=False)
            if seg.stats.npts == 0:
                day = day_end
                continue
            net, sta, loc, cha = (tr.stats.network, tr.stats.station,
                                  tr.stats.location, tr.stats.channel)
            year = day.year
            doy = day.julday
            dir_path = os.path.join(sds_root, str(year), net, sta, f"{cha}.D")
            os.makedirs(dir_path, exist_ok=True)
            fname = f"{net}.{sta}.{loc}.{cha}.D.{year}.{doy:03d}"
            seg.write(os.path.join(dir_path, fname), format="MSEED")
            day = day_end


def write_minimal_inventory(sta_meta: List[dict], network: str,
                            dt: float, out_path: str) -> None:
    """Write a minimal StationXML with no response stage -- synthetic data is
    already in the target physical unit, so downstream inference must be run
    with ``remove_response=False``."""
    from obspy.core.inventory import Inventory, Network, Station, Channel

    orientation = {"Z": (0.0, -90.0), "N": (0.0, 0.0), "E": (90.0, 0.0)}
    stations = []
    for m in sta_meta:
        channels = []
        for comp, (az, dip) in orientation.items():
            channels.append(Channel(
                code=f"{SDS_CHANNEL_BAND}{comp}", location_code="",
                latitude=m["lat"], longitude=m["lon"], elevation=0.0, depth=0.0,
                azimuth=az, dip=dip, sample_rate=1.0 / dt))
        stations.append(Station(
            code=m["sta"], latitude=m["lat"], longitude=m["lon"], elevation=0.0,
            channels=channels))
    inv = Inventory(networks=[Network(code=network, stations=stations)])
    inv.write(out_path, format="STATIONXML")


# ---------------------------------------------------------------------------
# Real station geometry pool (shared by event synthesis and NOISE graphs)
# ---------------------------------------------------------------------------

def load_station_coords(inventory_glob: str) -> Dict[str, Tuple[float, float]]:
    """Return ``{'NET.STA': (lat, lon)}`` from one or more StationXML files."""
    from obspy import read_inventory

    paths = sorted(glob.glob(inventory_glob))
    if not paths:
        raise SystemExit(f"No StationXML at {inventory_glob}")
    inv = read_inventory(paths[0])
    for p in paths[1:]:
        inv += read_inventory(p)
    coords: Dict[str, Tuple[float, float]] = {}
    for net in inv:
        for sta in net:
            coords[f"{net.code}.{sta.code}"] = (float(sta.latitude),
                                                float(sta.longitude))
    return coords


def pool_station_keys(noise_pool_dir: str) -> Set[str]:
    """Station keys (``NET.STA``) that have at least one snippet in the pool.

    Matches the ``fname.split('_')[0]`` indexing used by
    :func:`generate_real_noise_graphs`, so events can be restricted to exactly
    the stations the NOISE class draws from.
    """
    keys: Set[str] = set()
    for fpath in glob.glob(os.path.join(noise_pool_dir, "*.npz")):
        keys.add(os.path.basename(fpath).split("_")[0])
    return keys


def draw_station_subset(pool_keys, coords: Dict[str, Tuple[float, float]],
                        n_range: Tuple[int, int], rng, lat0: float, lon0: float
                        ) -> List[dict]:
    """Draw a random station subset from a pool of *real* coordinates.

    Shared by event synthesis (via ``generate_event``'s ``station_overrides``)
    and NOISE-graph generation so both classes see one identical network-
    geometry distribution.  Without this, event graphs (random synthetic
    layouts) and NOISE graphs (the real Eifel network) are trivially separable
    from ``edge_attr`` geometry alone — a leak that lets the GNN classify
    EVENT vs. NOISE without ever looking at the waveform.

    Returns a list of ``{"sta", "lat", "lon", "dist_m", "az_deg", "pool_key"}``
    dicts (aliases ``S00``…); the extra keys are ignored by
    ``make_targets_from_stations`` and harmless in the catalog.
    """
    from .schema import geodesic_dist_az

    pool_keys = list(pool_keys)
    k_max = min(int(n_range[1]), len(pool_keys))
    k_min = min(int(n_range[0]), k_max)
    n = int(rng.integers(k_min, k_max + 1))
    idx = rng.choice(len(pool_keys), size=n, replace=False)
    out = []
    for i, j in enumerate(idx):
        key = pool_keys[int(j)]
        lat, lon = coords[key]
        dist, az = geodesic_dist_az(lat0, lon0, float(lat), float(lon))
        out.append({"sta": f"S{i:02d}", "lat": float(lat), "lon": float(lon),
                    "dist_m": float(dist),
                    "az_deg": float(np.rad2deg(az)) % 360.0,
                    "pool_key": str(key)})
    return out


# ---------------------------------------------------------------------------
# Real-noise pool (used by the waveform generator)
# ---------------------------------------------------------------------------

def _parse_pool_timestamp(ts_str: str) -> Optional[int]:
    """Parse a pool filename's ``YYYYMMDDTHHMMSS`` segment to POSIX seconds
    (UTC), used to find station snippets extracted from the same real-world
    instant — see ``RealNoisePool.sample_synced``."""
    import datetime as _dt
    try:
        d = _dt.datetime.strptime(ts_str, "%Y%m%dT%H%M%S").replace(
            tzinfo=_dt.timezone.utc)
        return int(d.timestamp())
    except Exception:
        return None


class RealNoisePool:
    """Load .npz noise files (field 'noise', shape (C, N)) into an in-memory
    pool and return random snippets of length T on demand.

    Each file contains a noise recording from one station, e.g. produced by
    extract_noise().  Per synthetic trace a snippet from a random noise file
    is drawn and normalised to unit RMS so that the SNR parameter remains
    under the caller's control.

    Files following extract_noise's ``NET.STA_YYYYMMDDTHHMMSS.npz`` naming
    are additionally indexed by real-world timestamp (``by_time``).  This
    lets ``sample_synced`` draw several stations' noise from the SAME
    instant — genuinely correlated ambient noise (microseism, wind, cultural
    transients hitting several stations at once) — instead of ``sample``'s
    independent, zero-correlation-by-construction draws.
    """

    def __init__(self, noise_dir: str):
        self.snippets: list = []
        self.by_time: Dict[int, Dict[str, np.ndarray]] = {}
        if not noise_dir or not os.path.isdir(noise_dir):
            return
        for p in glob.glob(os.path.join(noise_dir, "*.npz")):
            try:
                z = np.load(p)
                arr = z["noise"].astype(np.float32)
                if arr.ndim == 1:
                    arr = arr[np.newaxis, :]
            except Exception:
                continue
            if arr.shape[1] < 512:
                continue
            self.snippets.append(arr)
            if arr.shape[0] >= 3:
                m = _POOL_FNAME_RE.match(os.path.basename(p))
                if m:
                    ts = _parse_pool_timestamp(m.group(3))
                    if ts is not None:
                        sta_key = f"{m.group(1)}.{m.group(2)}"
                        self.by_time.setdefault(ts, {})[sta_key] = arr
        if self.snippets:
            n_synced = sum(len(d) for d in self.by_time.values())
            print(f"[noise] Pool: {len(self.snippets)} noise files loaded "
                  f"({n_synced} timestamped across {len(self.by_time)} "
                  "distinct instants, for synchronised sampling).")
        else:
            print(f"[noise] Warning: no valid .npz in {noise_dir}. "
                  "Falling back to synthetic noise.")

    def __bool__(self) -> bool:
        return len(self.snippets) > 0

    def sample(self, T: int, rng) -> np.ndarray:
        """Return a (T,) snippet normalised to unit RMS, drawn independently
        (random file, random channel, random crop) — no cross-station or
        cross-component correlation.  Used as the per-trace fallback when
        ``sample_synced`` has no usable synchronised bucket."""
        arr = self.snippets[int(rng.g.integers(0, len(self.snippets)))]
        C, N = arr.shape
        ch = int(rng.g.integers(0, C))
        row = arr[ch]
        if N <= T:
            out = np.zeros(T, dtype=np.float32)
            out[:N] = row
        else:
            start = int(rng.g.integers(0, N - T))
            out = row[start:start + T].copy()
        rms = float(np.sqrt(np.mean(out ** 2)))
        return out / rms if rms > 1e-9 else out

    def sample_synced(self, n_sta_wanted: int, T: int, g
                      ) -> Optional[Dict[str, np.ndarray]]:
        """Draw noise for up to ``n_sta_wanted`` stations from ONE shared
        real-world timestamp bucket, with the SAME crop offset applied to
        every station — i.e. genuinely simultaneous, naturally correlated
        ambient noise, unlike ``sample``'s independent per-call draws.

        Returns ``{sta_key: (C, T) array}`` covering as many of the wanted
        stations as the chosen bucket has (may be fewer than
        ``n_sta_wanted``), or ``None`` if the pool has no timestamp index or
        no bucket has at least ``min(n_sta_wanted, 2)`` stations with a
        snippet >= T samples long.

        ``g`` is a plain ``numpy.random.Generator`` (unlike ``sample``,
        which takes the ``_RNG`` adapter — callers pass ``rng.g``).
        """
        if not self.by_time:
            return None
        need = min(n_sta_wanted, 2)
        candidates = []
        for d in self.by_time.values():
            long_enough = {k: a for k, a in d.items() if a.shape[1] >= T}
            if len(long_enough) >= need:
                candidates.append(long_enough)
        if not candidates:
            return None
        bucket = candidates[int(g.integers(0, len(candidates)))]
        keys = list(bucket.keys())
        g.shuffle(keys)
        keys = keys[:n_sta_wanted]
        min_n = min(bucket[k].shape[1] for k in keys)
        start = int(g.integers(0, min_n - T + 1)) if min_n > T else 0
        return {k: bucket[k][:, start:start + T].astype(np.float32) for k in keys}


def apply_noise_and_snr(traces, snr_db: float, exponent: float, p_window,
                        rng, noise_pool: Optional[RealNoisePool] = None,
                        real_noise_prob: float = 0.7,
                        correlated_noise_prob: float = 0.5,
                        bandpass: Optional[Tuple[float, float]] = None):
    """Set a target SNR.  Noise comes from the real pool (when available and
    randomly selected) or from the 1/f model as fallback.

    Real noise is heterogeneous, non-stationary, and contains cultural
    transients — exactly what the network encounters in real data.  This
    closes the domain gap much better than stationary 1/f noise.

    correlated_noise_prob
        When real noise is used, this is the probability of drawing it as
        ONE synchronised multi-station snapshot (``RealNoisePool.
        sample_synced``) instead of independent per-trace draws
        (``RealNoisePool.sample``). Synced sampling also keeps a station's
        Z/N/E on the same real recording (``sample`` draws each component
        independently, even within one station). Any station the
        synchronised bucket doesn't cover falls back to an independent
        draw, so this degrades gracefully rather than failing outright.
        Matching this against ``generate_real_noise_graphs``'s
        ``correlated_frac`` keeps "any inter-station correlation" from
        being a free detect_bce shortcut against the NOISE class — the GNN
        still has to find the source-consistent moveout on top of it.
    bandpass
        Passband applied to the 1/f fallback noise so it matches the
        bandpassed event waveforms (no out-of-band spectral shortcut).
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

    synced: Dict[str, np.ndarray] = {}
    comp_idx = {"Z": 0, "N": 1, "E": 2}
    if use_real and rng.random() < correlated_noise_prob:
        stas = sorted({tr.station for tr in traces})
        n_ref = max((tr.ydata.size for tr in traces), default=0)
        bucket = noise_pool.sample_synced(len(stas), n_ref, rng.g)
        if bucket is not None:
            # Positional assignment: this event's synthetic station codes
            # (e.g. "S00") carry no real station identity, so we only need
            # a consistent per-station array, not a name match.
            synced = dict(zip(stas, bucket.values()))

    for tr in traces:
        n = tr.ydata.size
        comp = tr.channel[-1] if tr.channel else ""
        arr3 = synced.get(tr.station)
        if arr3 is not None and comp in comp_idx:
            row = arr3[comp_idx[comp]]
            nz = row[:n] if row.size >= n else np.pad(row, (0, n - row.size))
        elif use_real:
            nz = noise_pool.sample(n, rng)
        else:
            nz = colored_noise(n, tr.deltat, exponent, rng, bandpass=bandpass)
        tr.set_ydata((tr.ydata + target_noise_rms * nz).astype(np.float32))
    return traces


# ---------------------------------------------------------------------------
# Real-noise extraction from SDS archives
# ---------------------------------------------------------------------------

def _parse_time(s: str) -> float:
    """Parse a time string including +00:00 timezone suffix (QSeek/DLF format)."""
    from obspy import UTCDateTime
    from datetime import datetime as _dt
    import datetime as _datetime
    s = str(s).strip()
    try:
        return float(UTCDateTime(s))
    except Exception:
        pass
    dt = _dt.fromisoformat(s)
    if dt.tzinfo is not None:
        dt = dt.astimezone(_datetime.timezone.utc).replace(tzinfo=None)
    return float(UTCDateTime(dt))


def load_event_times(catalog_specs: List[str]) -> List[float]:
    """Load origin times from catalog files for noise-window exclusion."""
    from obspy import UTCDateTime, read_events
    times = []
    TIME_COLS = ["time", "origin_time", "datetime", "t0", "starttime",
                 "otime", "Time", "OriginTime"]
    for spec in catalog_specs:
        parts = spec.split(":", 2)
        if len(parts) < 2:
            continue
        _, path = parts[0], parts[1]
        timecol = parts[2] if len(parts) > 2 else None
        ext = os.path.splitext(path)[1].lower()
        try:
            if ext in (".xml", ".qml", ".quakeml"):
                for ev in read_events(path):
                    o = ev.preferred_origin() or (ev.origins[0] if ev.origins else None)
                    if o and o.time:
                        times.append(float(o.time))
            elif ext == ".dat":
                from obspy import UTCDateTime as _UTC
                with open(path, newline="", encoding="utf-8-sig") as fh:
                    for line in fh:
                        cols = [c.strip() for c in line.strip().split("\t")]
                        if len(cols) < 2:
                            continue
                        date_s, time_s = cols[0].strip(), cols[1].strip()
                        if len(date_s) > 8:
                            parts2 = date_s.split()
                            if len(parts2) >= 2:
                                date_s, time_s = parts2[0], parts2[1]
                            else:
                                date_s = date_s[:8]
                        time_s = time_s.zfill(4)
                        if len(date_s) == 8 and date_s.isdigit():
                            try:
                                times.append(float(_UTC(
                                    int(date_s[:4]), int(date_s[4:6]),
                                    int(date_s[6:8]),
                                    int(time_s[:2]), int(time_s[2:4]), 0)))
                            except Exception:
                                pass
            elif ext in (".json", ".jsonl"):
                with open(path) as fh:
                    txt = fh.read()
                rows = ([json.loads(l) for l in txt.splitlines() if l.strip()]
                        if ext == ".jsonl" else json.loads(txt))
                if isinstance(rows, dict):
                    rows = rows.get("events", rows.get("detections", []))
                for r in rows:
                    tc = timecol or next((c for c in TIME_COLS if c in r), None)
                    if tc and r.get(tc):
                        try:
                            times.append(_parse_time(r[tc]))
                        except Exception:
                            pass
            else:
                with open(path, newline="", encoding="utf-8-sig") as fh:
                    sample = fh.read(4096)
                    fh.seek(0)
                    delim = "\t" if ("\t" in sample and
                                     sample.count("\t") > sample.count(",")) else ","
                    rd = csv.DictReader(fh, delimiter=delim)
                    cols = [c.strip() for c in (rd.fieldnames or [])]
                    tc = timecol or next((c for c in TIME_COLS if c in cols), None)
                    if tc:
                        for row in rd:
                            v = (row.get(tc) or "").strip()
                            if v:
                                try:
                                    times.append(_parse_time(v))
                                except Exception:
                                    pass
        except Exception as e:
            print(f"[warn] Catalog {path}: {e}")
    times.sort()
    print(f"[noise_ex] {len(times)} catalog times loaded (exclusion windows).")
    return times


def is_quiet(t0: float, window_s: float, event_times: List[float],
             margin_s: float = 30.0) -> bool:
    """True if no catalog event falls within [t0-margin, t0+window+margin]."""
    lo = t0 - margin_s
    hi = t0 + window_s + margin_s
    for et in event_times:
        if et > hi:
            break
        if lo <= et <= hi:
            return False
    return True


def trace_quality_ok(arr: np.ndarray, max_gap_frac: float = 0.05,
                     clip_sigma: float = 40.0) -> bool:
    """Check for gaps, clipping, NaN/Inf."""
    flat = arr.flatten()
    n_bad = int(np.sum(~np.isfinite(flat)))
    if n_bad / flat.size > max_gap_frac:
        return False
    clean = flat[np.isfinite(flat)]
    if clean.size == 0:
        return False
    diffs = np.diff(clean)
    if len(diffs) and np.sum(diffs == 0) / len(diffs) > max_gap_frac:
        return False
    mad = float(np.median(np.abs(clean - np.median(clean))))
    if mad > 0 and np.abs(clean).max() / max((mad / 0.6745), 1e-12) > clip_sigma:
        return False
    return True


_POOL_FNAME_RE = re.compile(r"^([^.]+)\.([^_]+)_(\d{8}T\d{6})\.npz$")


def _scan_existing_pool(out_dir: str, stations: Dict[str, dict]
                        ) -> Tuple[Dict[str, int], Dict[str, Set[int]]]:
    """Inspect out_dir for windows already extracted (matched by the
    ``NET.STA_YYYYMMDDTHHMMSS.npz`` filename convention), so a re-run --
    serial resume after interruption, or parallel across a fresh set of
    workers -- skips them instead of re-fetching/re-processing.

    Returns
    -------
    counts
        ``sta_key -> number of files already on disk`` (used to cap at
        ``max_per_station`` without re-scanning that station at all).
    done_window_starts
        ``sta_key -> set of window-start POSIX timestamps (rounded to the
        second) already extracted`` -- checked per-candidate-window so a
        partially-done station resumes past exactly what it already has,
        not just from scratch up to its old count.
    """
    from obspy import UTCDateTime

    counts = {k: 0 for k in stations}
    done: Dict[str, Set[int]] = {k: set() for k in stations}
    if not os.path.isdir(out_dir):
        return counts, done
    for fname in os.listdir(out_dir):
        m = _POOL_FNAME_RE.match(fname)
        if not m:
            continue
        sta_key = f"{m.group(1)}.{m.group(2)}"
        if sta_key not in stations:
            continue
        try:
            w0 = round(float(UTCDateTime(m.group(3))))
        except Exception:
            continue
        counts[sta_key] += 1
        done[sta_key].add(w0)
    return counts, done


def _extract_one_station(inventory_glob: str, sds_root: str, sta_key: str,
                         m: dict, hour_candidates: List[float],
                         existing_count: int, done_window_starts: Set[int],
                         max_per_station: int, window_s: float,
                         event_times: List[float], flo: float, fhi: float,
                         pre_filt: tuple, remove_response: bool,
                         output_unit: str, target_sps: float, out_dir: str,
                         on_saved=None) -> int:
    """Extract up to ``max_per_station - existing_count`` NEW quiet windows
    for one station, skipping any window already in ``done_window_starts``.

    Self-contained (re-reads the inventory and opens its own SDS client)
    rather than taking live ObsPy objects, so this can be called directly
    from a worker process -- Inventory/Client objects aren't reliably
    picklable/shareable across a ProcessPoolExecutor boundary, and the
    re-parse cost (a handful of small StationXML files) is negligible next
    to the archive I/O this function spends most of its time on.

    ``on_saved``, if given, is called (no args) once per newly written
    window -- used for live per-window progress in the serial path; left
    None in the parallel path, where progress is only granular per station
    (see extract_noise).
    """
    from obspy import UTCDateTime, read_inventory
    from obspy.clients.filesystem.sds import Client

    count = existing_count
    if count >= max_per_station:
        return 0

    paths = sorted(glob.glob(inventory_glob))
    inv = read_inventory(paths[0])
    for p in paths[1:]:
        inv += read_inventory(p)
    client = Client(sds_root)

    T = int(round(window_s * target_sps))
    n_new = 0

    for h_start in hour_candidates:
        if count >= max_per_station:
            break
        w0 = h_start
        while count < max_per_station and w0 + window_s <= h_start + 3600.0:
            if round(w0) in done_window_starts:
                w0 += window_s
                continue
            if not is_quiet(w0, window_s, event_times):
                w0 += window_s
                continue
            try:
                st = client.get_waveforms(
                    m["net"], m["sta"], m["loc"], m["band"] + "*",
                    UTCDateTime(w0), UTCDateTime(w0 + window_s))
            except Exception:
                w0 += window_s
                continue
            if not st:
                w0 += window_s
                continue
            st.merge(method=1, fill_value=None)
            try:
                st.detrend("demean")
                st.detrend("linear")
                st.taper(0.02)
                if remove_response:
                    try:
                        st.remove_response(
                            inventory=inv, output=output_unit,
                            pre_filt=pre_filt, water_level=60,
                            zero_mean=False, taper=False)
                    except Exception:
                        w0 += window_s
                        continue
                st.filter("bandpass", freqmin=flo, freqmax=fhi,
                          corners=4, zerophase=True)
                for tr in st:
                    if abs(tr.stats.sampling_rate - target_sps) > 1e-6:
                        tr.resample(target_sps)
                try:
                    st.rotate("->ZNE", inventory=inv)
                except Exception:
                    pass
            except Exception:
                w0 += window_s
                continue

            rows = []
            ok = True
            for comp in ("Z", "N", "E"):
                tr = next((t for t in st if t.stats.channel[-1] == comp), None)
                if tr is None:
                    fb = {"N": "1", "E": "2"}.get(comp)
                    tr = next((t for t in st
                              if fb and t.stats.channel[-1] == fb), None)
                if tr is None:
                    ok = False
                    break
                data = np.asarray(tr.data, dtype=np.float32)
                if data.size < T:
                    ok = False
                    break
                rows.append(data[:T])

            if not ok:
                w0 += window_s
                continue
            arr = np.stack(rows, 0)
            if not trace_quality_ok(arr):
                w0 += window_s
                continue

            fname = (f"{m['net']}.{m['sta']}_"
                     f"{UTCDateTime(w0).strftime('%Y%m%dT%H%M%S')}.npz")
            np.savez_compressed(os.path.join(out_dir, fname), noise=arr)
            count += 1
            n_new += 1
            if on_saved is not None:
                on_saved()
            w0 += window_s

    return n_new


class _NullProgress:
    """No-op stand-in for rich.progress.Progress when rich isn't installed."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def add_task(self, *a, **k):
        return None

    def update(self, *a, **k):
        pass


def extract_noise(sds_root: str, inventory_glob: str, out_dir: str,
                  target_sps: float, bandpass: Tuple[float, float],
                  start: str, end: str, window_s: float = 120.0,
                  quiet_hour: Optional[int] = 3, max_per_station: int = 50,
                  channel_priority: str = "HH,BH,EH,SH,HN,DP,DH",
                  catalog_specs: Optional[List[str]] = None,
                  remove_response: bool = True,
                  output_unit: str = "VEL",
                  num_workers: int = 0) -> int:
    """Extract quiet noise windows from an SDS archive and save as .npz files.

    remove_response
        Must match the live detection pipeline (grapheq.inference.io.
        load_window_streams, which always removes response). Extracting raw,
        uncalibrated counts here while inference removes instrument response
        gives the network two different physical representations of "noise"
        to reconcile — MAD node-normalisation only strips scale, not the
        spectral/phase shape response removal changes, so a train/inference
        gap here becomes a learnable (spurious) shortcut. Default True.
    output_unit
        Target unit for response removal — must match training synthesis
        (GenConfig.quantity, default "velocity") and live inference
        (inference.output_unit in configs/detect.yaml, default "VEL").
    num_workers
        >0 parallelises across stations via ProcessPoolExecutor (each
        station's search is fully independent -- own client, own inventory
        parse, own file writes, so no shared state / races between workers).
        0 (default) runs serially in-process with live per-window progress.
    resume
        Always on, not a flag: at startup this scans out_dir for windows
        already extracted (by filename) and skips them -- interrupting and
        re-running, or re-running with a different num_workers, never
        re-fetches/re-processes what's already there.
    """
    from obspy import UTCDateTime, read_inventory

    os.makedirs(out_dir, exist_ok=True)
    event_times = load_event_times(catalog_specs) if catalog_specs else []

    paths = sorted(glob.glob(inventory_glob))
    if not paths:
        raise SystemExit(f"No StationXML found at {inventory_glob}")
    inv = read_inventory(paths[0])
    for p in paths[1:]:
        inv += read_inventory(p)

    prio = [b.strip() for b in channel_priority.split(",")]
    stations = {}
    for net in inv:
        for sta in net:
            key = f"{net.code}.{sta.code}"
            groups = {}
            for ch in sta.channels:
                groups.setdefault((ch.location_code, ch.code[:2]),
                                  set()).add(ch.code[-1])
            chosen = None
            for band in prio:
                for (loc, b), comps in groups.items():
                    if b != band:
                        continue
                    if "Z" in comps and ({"N", "E"} <= comps or {"1", "2"} <= comps):
                        chosen = (loc, band)
                        break
                if chosen:
                    break
            if chosen:
                stations[key] = {"net": net.code, "sta": sta.code,
                                  "loc": chosen[0], "band": chosen[1]}
    print(f"[noise_ex] {len(stations)} stations.")

    nyq = 0.5 * target_sps
    flo = max(bandpass[0], 1e-3)
    fhi = min(bandpass[1], 0.9 * nyq)
    # Same water-level pre-filter construction as
    # grapheq.inference.io.load_window_streams, so training-time noise and
    # live-inference waveforms go through matched response-removal stabilisation.
    pre_filt = (flo * 0.5, flo, fhi, min(fhi * 1.2, 0.95 * nyq))

    t0_utc = UTCDateTime(start)
    t1_utc = UTCDateTime(end)
    t = float(t0_utc)
    end_f = float(t1_utc)
    hour_candidates = []
    while t < end_f:
        ut = UTCDateTime(t)
        if quiet_hour is None or ut.hour == quiet_hour:
            hour_candidates.append(t)
        t += 3600.0
    print(f"[noise_ex] {len(hour_candidates)} hour candidates.")

    counts, done_windows = _scan_existing_pool(out_dir, stations)
    n_existing = sum(counts.values())
    if n_existing:
        print(f"[noise_ex] resuming: {n_existing} windows already in {out_dir} "
              f"-- will skip those and top up to max_per_station={max_per_station}.")

    # Per-station remaining quota, clamped at 0 -- NOT
    # len(stations)*max_per_station - n_existing. A station that already has
    # more than max_per_station (from a run predating the mid-hour quota-check
    # fix above) contributes a surplus that the naive global subtraction would
    # incorrectly credit against other stations' remaining work, understating
    # the true total and making the progress bar overshoot past 100%.
    remaining_target = sum(max(max_per_station - counts.get(k, 0), 0) for k in stations)
    station_items = list(stations.items())

    if _RICH:
        progress_cm = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("[cyan]{task.fields[station]}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        )
    else:
        progress_cm = None

    def _make_progress():
        return progress_cm if progress_cm is not None else _NullProgress()

    n_new = 0
    with _make_progress() as prog:
        task = prog.add_task("[bold cyan]Extracting noise...",
                             total=remaining_target, station="")

        if num_workers > 0:
            with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as pool:
                futures = {
                    pool.submit(
                        _extract_one_station, inventory_glob, sds_root, sta_key, m,
                        hour_candidates, counts.get(sta_key, 0),
                        done_windows.get(sta_key, set()), max_per_station,
                        window_s, event_times, flo, fhi, pre_filt,
                        remove_response, output_unit, target_sps, out_dir,
                    ): sta_key
                    for sta_key, m in station_items
                }
                done_stations = 0
                for fut in concurrent.futures.as_completed(futures):
                    sta_key = futures[fut]
                    done_stations += 1
                    try:
                        added = fut.result()
                    except Exception as exc:
                        print(f"[warn] station {sta_key} failed: {exc}")
                        added = 0
                    n_new += added
                    # Per-station granularity only: individual workers can't
                    # push live per-window updates into this process's Progress.
                    prog.update(task, advance=added,
                               station=f"{sta_key} ({done_stations}/{len(station_items)} stations)")
                    if not _RICH:
                        print(f"[noise_ex] station {done_stations}/{len(station_items)}: "
                              f"{sta_key} (+{added} new, {n_new} new total)")
        else:
            for i, (sta_key, m) in enumerate(station_items):
                if _RICH:
                    prog.update(task, station=f"{sta_key} ({i + 1}/{len(station_items)} stations)")
                elif i % 5 == 0 or i == len(station_items) - 1:
                    print(f"[noise_ex] station {i + 1}/{len(station_items)}: {sta_key} "
                          f"({n_new} new so far)")
                added = _extract_one_station(
                    inventory_glob, sds_root, sta_key, m, hour_candidates,
                    counts.get(sta_key, 0), done_windows.get(sta_key, set()),
                    max_per_station, window_s, event_times, flo, fhi, pre_filt,
                    remove_response, output_unit, target_sps, out_dir,
                    on_saved=lambda: prog.update(task, advance=1))
                n_new += added

    total = n_existing + n_new
    print(f"[noise_ex] {total} noise snippets total ({n_new} new this run) -> {out_dir}")
    return total


# ---------------------------------------------------------------------------
# Build NOISE-class training graphs from the real noise pool
# ---------------------------------------------------------------------------

def generate_real_noise_graphs(
        noise_pool_dir: str,
        inventory_glob: str,
        out_dir: str,
        n_events: int,
        T: int,
        dt: float,
        n_stations_range: Tuple[int, int] = (5, 15),
        correlated_frac: float = 0.5,
        seed: int = 0,
) -> int:
    """Create NOISE-class graph events from real station noise snippets.

    Each generated event picks ``n_stations`` random stations and loads one
    of their pre-extracted noise windows, crops to ``T`` samples, and writes
    a dataset-compatible .npz + catalog entry.

    ``correlated_frac`` of the graphs are instead built from ONE shared
    real-world timestamp bucket across all their stations (genuinely
    correlated ambient noise — microseism, wind, cultural transients hitting
    several stations at once — with the same crop offset for every station
    so the natural correlation is preserved). Without this, NOISE graphs
    have zero inter-station correlation by construction while every event
    graph is correlated by its shared physical source, letting a GNN
    separate the two classes on "is there any cross-station correlation at
    all" rather than learning genuine source-consistent moveout — see
    ``apply_noise_and_snr``'s matching ``correlated_noise_prob`` for event
    backgrounds. The remainder keep the original independent-per-station
    sampling: most real quiet background at typical inter-station spacing
    genuinely is uncorrelated, so the network should see both.

    Parameters
    ----------
    noise_pool_dir
        Directory produced by :func:`extract_noise` (one .npz per
        station-window containing ``{'noise': (3, N)}``, named
        ``NET.STA_YYYYMMDDTHHMMSS.npz``).
    inventory_glob
        Glob for StationXML files — used to get station coordinates.
    out_dir
        Output dataset directory (appended to existing catalog.jsonl).
    n_events
        Number of NOISE graph events to generate.
    T
        Window length in samples (must be <= pool snippet length).
    dt
        Sampling interval in seconds.
    n_stations_range
        (min, max) number of stations per graph (inclusive).
    correlated_frac
        Target fraction of graphs built from a synchronised timestamp
        bucket (falls back to independent sampling per graph if no bucket
        large enough is available).
    seed
        RNG seed for reproducibility.
    """
    from obspy import read_inventory

    os.makedirs(out_dir, exist_ok=True)

    # Read station coordinates from inventory
    paths = sorted(glob.glob(inventory_glob))
    if not paths:
        raise SystemExit(f"No StationXML at {inventory_glob}")
    inv = read_inventory(paths[0])
    for p in paths[1:]:
        inv += read_inventory(p)
    coords: dict = {}
    for net in inv:
        for sta in net:
            key = f"{net.code}.{sta.code}"
            coords[key] = (float(sta.latitude), float(sta.longitude))

    # Index the noise pool: {station_key: [path, ...]}, plus by shared
    # real-world timestamp for synchronised (correlated) sampling.
    pool: dict = {}
    by_time: Dict[int, Dict[str, str]] = {}
    for fpath in glob.glob(os.path.join(noise_pool_dir, "*.npz")):
        fname = os.path.basename(fpath)
        sta_key = fname.split("_")[0]
        if sta_key not in coords:
            continue
        pool.setdefault(sta_key, []).append(fpath)
        m = _POOL_FNAME_RE.match(fname)
        if m:
            ts = _parse_pool_timestamp(m.group(3))
            if ts is not None:
                by_time.setdefault(ts, {})[sta_key] = fpath
    if len(pool) < 2:
        raise SystemExit(f"Too few stations in noise pool with known coordinates: {len(pool)}")
    time_buckets = [d for d in by_time.values() if len(d) >= 2]
    print(f"[real_noise] {len(pool)} stations, "
          f"{sum(len(v) for v in pool.values())} snippets, "
          f"{len(time_buckets)} synchronised time buckets (>=2 stations) "
          f"-> {n_events} graphs ({correlated_frac:.0%} correlated target)")

    pool_keys = sorted(pool.keys())
    rng = np.random.default_rng(seed)
    cat_path = os.path.join(out_dir, "catalog.jsonl")
    n_ok = 0
    n_correlated = 0

    with open(cat_path, "a") as cat:
        for i in range(n_events):
            n_sta = int(rng.integers(n_stations_range[0],
                                     min(n_stations_range[1], len(pool_keys)) + 1))

            chosen_bucket = None
            if time_buckets and rng.random() < correlated_frac:
                eligible = [d for d in time_buckets if len(d) >= min(n_sta, 2)]
                if eligible:
                    chosen_bucket = eligible[int(rng.integers(0, len(eligible)))]

            data_rows, codes, stations_meta = [], [], []
            ok = True

            if chosen_bucket is not None:
                # Synchronised: same crop offset across every station in
                # this bucket, so their natural correlation is preserved.
                bkeys = list(chosen_bucket.keys())
                rng.shuffle(bkeys)
                bkeys = bkeys[:n_sta]
                arrs = {}
                min_n = None
                for sta_key in bkeys:
                    try:
                        arr = np.load(chosen_bucket[sta_key])["noise"]
                    except Exception:
                        continue
                    if arr.shape[1] < T:
                        continue
                    arrs[sta_key] = arr
                    min_n = arr.shape[1] if min_n is None else min(min_n, arr.shape[1])
                if len(arrs) >= 2:
                    start = int(rng.integers(0, min_n - T + 1))
                    for si, sta_key in enumerate(arrs):
                        arr = arrs[sta_key][:, start:start + T].astype(np.float32)
                        alias = f"S{si:02d}"
                        for ci, comp in enumerate("ZNE"):
                            data_rows.append(arr[ci])
                            codes.append(f".{alias}..{comp}")
                        lat, lon = coords[sta_key]
                        stations_meta.append({
                            "sta": alias, "lat": lat, "lon": lon,
                            "dist_m": None, "az_deg": None,
                        })
                    n_correlated += 1
                else:
                    chosen_bucket = None   # too few valid snippets -> fall back below

            if chosen_bucket is None:
                chosen = rng.choice(pool_keys, size=n_sta, replace=False).tolist()
                for si, sta_key in enumerate(chosen):
                    fpath = pool[sta_key][int(rng.integers(len(pool[sta_key])))]
                    try:
                        arr = np.load(fpath)["noise"]  # (3, N)
                    except Exception:
                        ok = False; break
                    if arr.shape[1] < T:
                        ok = False; break
                    # Random crop within the snippet
                    max_start = arr.shape[1] - T
                    start = int(rng.integers(0, max_start + 1))
                    arr = arr[:, start:start + T].astype(np.float32)

                    alias = f"S{si:02d}"
                    for ci, comp in enumerate("ZNE"):
                        data_rows.append(arr[ci])
                        codes.append(f".{alias}..{comp}")
                    lat, lon = coords[sta_key]
                    stations_meta.append({
                        "sta": alias, "lat": lat, "lon": lon,
                        "dist_m": None, "az_deg": None,
                    })
                if not ok:
                    continue

            data = np.stack(data_rows, axis=0).astype(np.float32)
            eid = f"realnoise_{i:06d}"
            np.savez_compressed(
                os.path.join(out_dir, f"event_{eid}.npz"),
                data=data, channel_codes=np.array(codes),
                dt=np.float32(dt), event_class="NOISE")
            label = {
                "event_id": eid,
                "event_class": "NOISE",
                "is_kinematic_resonance": False,
                "depth_m": None, "magnitude": None, "scalar_moment_Nm": None,
                "strike": None, "dip": None, "rake": None,
                "clvd_frac": None, "iso_frac": None,
                "stf": {"stf": "none"},
                "snr_db": None, "quantity": None,
                "dt_s": float(dt),
                "n_channels": int(data.shape[0]),
                "n_samples": int(data.shape[1]),
                "t_start_rel_source_s": None,
                "stations": stations_meta,
                "phases_rel_source_s": {},
                "channel_codes": codes,
                "correlated_noise": chosen_bucket is not None,
            }
            cat.write(json.dumps(label) + "\n")
            n_ok += 1
            if (n_ok % 200 == 0):
                print(f"[real_noise] {n_ok}/{n_events} graphs written "
                      f"({n_correlated} correlated so far)")

    print(f"[real_noise] {n_ok} real NOISE graphs -> {out_dir} "
          f"({n_correlated} correlated, {n_ok - n_correlated} independent)")
    return n_ok
