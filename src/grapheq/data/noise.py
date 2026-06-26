"""Noise utilities: real-noise pool, synthetic noise generation, and noise extraction.

Merges the logic from the original generate_noise.py and extract_noise.py.
"""
from __future__ import annotations

import csv
import glob
import json
import os
from typing import List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Shared: coloured noise
# ---------------------------------------------------------------------------

def colored_noise(n: int, dt: float, exponent: float, rng) -> np.ndarray:
    """1/f**exponent coloured noise (0=white, ~1=pink/red), unit std."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=dt)
    scale = np.ones_like(freqs)
    nz = freqs > 0
    scale[nz] = 1.0 / np.power(freqs[nz], exponent / 2.0)
    noisy = np.fft.irfft(spec * scale, n=n)
    std = noisy.std()
    return (noisy / std if std > 0 else noisy).astype(np.float32)


# ---------------------------------------------------------------------------
# Real-noise pool (used by the waveform generator)
# ---------------------------------------------------------------------------

class RealNoisePool:
    """Load .npz noise files (field 'noise', shape (C, N)) into an in-memory
    pool and return random snippets of length T on demand.

    Each file contains a noise recording from one station, e.g. produced by
    extract_noise().  Per synthetic trace a snippet from a random noise file
    is drawn and normalised to unit RMS so that the SNR parameter remains
    under the caller's control.
    """

    def __init__(self, noise_dir: str):
        self.snippets: list = []
        if not noise_dir or not os.path.isdir(noise_dir):
            return
        for p in glob.glob(os.path.join(noise_dir, "*.npz")):
            try:
                z = np.load(p)
                arr = z["noise"].astype(np.float32)
                if arr.ndim == 1:
                    arr = arr[np.newaxis, :]
                if arr.shape[1] >= 512:
                    self.snippets.append(arr)
            except Exception:
                continue
        if self.snippets:
            print(f"[noise] Pool: {len(self.snippets)} noise files loaded.")
        else:
            print(f"[noise] Warning: no valid .npz in {noise_dir}. "
                  "Falling back to synthetic noise.")

    def __bool__(self) -> bool:
        return len(self.snippets) > 0

    def sample(self, T: int, rng) -> np.ndarray:
        """Return a (T,) snippet normalised to unit RMS."""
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


def apply_noise_and_snr(traces, snr_db: float, exponent: float, p_window,
                        rng, noise_pool: Optional[RealNoisePool] = None,
                        real_noise_prob: float = 0.7):
    """Set a target SNR.  Noise comes from the real pool (when available and
    randomly selected) or from the 1/f model as fallback.

    Real noise is heterogeneous, non-stationary, and contains cultural
    transients — exactly what the network encounters in real data.  This
    closes the domain gap much better than stationary 1/f noise.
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


# ---------------------------------------------------------------------------
# Pure-noise graph generator (negative class for the GNN)
# ---------------------------------------------------------------------------

def infer_template(dataset_dir: str) -> dict:
    """Infer dt, n_samples, component order, and geometry from an existing dataset."""
    cfg = {}
    cfg_path = os.path.join(dataset_dir, "gen_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as fh:
            cfg = json.load(fh).get("config", {})

    sample = None
    for p in sorted(glob.glob(os.path.join(dataset_dir, "event_*.npz"))):
        if "noise" in os.path.basename(p):
            continue
        sample = p
        break
    if sample is None:
        raise SystemExit(
            f"No event .npz found in {dataset_dir} — generate events first.")

    z = np.load(sample, allow_pickle=True)
    dt = float(z["dt"])
    n_samples = int(z["data"].shape[1])
    codes = [str(c) for c in z["channel_codes"]]
    comps = []
    for c in codes:
        comp = c.split(".")[-1]
        if comp not in comps:
            comps.append(comp)
    channels = "".join(comps) if comps else cfg.get("channels", "ZNE")

    return dict(
        dt=dt,
        n_samples=n_samples,
        channels=channels,
        lat0=float(cfg.get("lat0", 50.40)),
        lon0=float(cfg.get("lon0", 7.27)),
        n_stations=tuple(cfg.get("n_stations", [5, 12])),
        dist_range=tuple(cfg.get("dist_range_m", [3000.0, 60000.0])),
        noise_exp=float(cfg.get("noise_color_exponent", 1.0)),
    )


def make_noise_event(tpl: dict, rng) -> Tuple[np.ndarray, List[str], List[dict]]:
    """Generate a single pure-noise event matching the template geometry."""
    from ..data.schema import ne_to_latlon

    n_sta = int(rng.integers(tpl["n_stations"][0], tpl["n_stations"][1] + 1))
    stations, data_rows, codes = [], [], []
    for i in range(n_sta):
        dist = float(rng.uniform(*tpl["dist_range"]))
        az = float(rng.uniform(0.0, 360.0))
        north = dist * np.cos(np.deg2rad(az))
        east = dist * np.sin(np.deg2rad(az))
        lat, lon = ne_to_latlon(tpl["lat0"], tpl["lon0"], north, east)
        sta = "S%02d" % i
        stations.append({"sta": sta, "lat": lat, "lon": lon,
                         "dist_m": dist, "az_deg": az})
        amp = float(10.0 ** rng.uniform(-1.0, 1.0))
        for cha in tpl["channels"]:
            nz = amp * colored_noise(tpl["n_samples"], tpl["dt"],
                                     tpl["noise_exp"], rng)
            data_rows.append(nz)
            codes.append(f".{sta}..{cha}")
    data = np.stack(data_rows, axis=0).astype(np.float32)
    return data, codes, stations


def generate_noise_dataset(dataset_dir: str, n_events: int, seed: int = 0,
                            out_dir: Optional[str] = None) -> int:
    """Append pure-noise events to an existing dataset directory."""
    out_dir = out_dir or dataset_dir
    os.makedirs(out_dir, exist_ok=True)
    tpl = infer_template(dataset_dir)
    print(f"[info] Template: dt={tpl['dt']}s, n_samples={tpl['n_samples']}, "
          f"channels={tpl['channels']}, stations={tpl['n_stations']}")

    rng = np.random.default_rng(seed)
    cat_path = os.path.join(out_dir, "catalog.jsonl")
    n_ok = 0
    with open(cat_path, "a") as cat:
        for i in range(n_events):
            eid = f"noise_{i:06d}"
            data, codes, stations = make_noise_event(tpl, rng)
            np.savez_compressed(
                os.path.join(out_dir, f"event_{eid}.npz"),
                data=data, channel_codes=np.array(codes),
                dt=np.float32(tpl["dt"]), event_class="NOISE")
            label = {
                "event_id": eid,
                "event_class": "NOISE",
                "is_kinematic_resonance": False,
                "depth_m": None, "magnitude": None, "scalar_moment_Nm": None,
                "strike": None, "dip": None, "rake": None,
                "clvd_frac": None, "iso_frac": None,
                "stf": {"stf": "none"},
                "snr_db": None,
                "quantity": None,
                "dt_s": float(tpl["dt"]),
                "n_channels": int(data.shape[0]),
                "n_samples": int(data.shape[1]),
                "t_start_rel_source_s": None,
                "stations": stations,
                "phases_rel_source_s": {},
                "channel_codes": codes,
            }
            cat.write(json.dumps(label) + "\n")
            n_ok += 1
            if (i + 1) % 50 == 0:
                print(f"[info] {i + 1}/{n_events} noise graphs generated")
    print(f"[done] {n_ok} NOISE graphs -> {out_dir}")
    return n_ok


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


def extract_noise(sds_root: str, inventory_glob: str, out_dir: str,
                  target_sps: float, bandpass: Tuple[float, float],
                  start: str, end: str, window_s: float = 120.0,
                  quiet_hour: Optional[int] = 3, max_per_station: int = 50,
                  channel_priority: str = "HH,BH,EH,SH,HN,DP,DH",
                  catalog_specs: Optional[List[str]] = None) -> int:
    """Extract quiet noise windows from an SDS archive and save as .npz files."""
    from obspy import UTCDateTime, read_inventory
    from obspy.clients.filesystem.sds import Client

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

    client = Client(sds_root)
    nyq = 0.5 * target_sps
    flo = max(bandpass[0], 1e-3)
    fhi = min(bandpass[1], 0.9 * nyq)
    T = int(round(window_s * target_sps))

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

    counts = {k: 0 for k in stations}
    for sta_key, m in stations.items():
        if counts.get(sta_key, 0) >= max_per_station:
            continue
        for h_start in hour_candidates:
            if counts.get(sta_key, 0) >= max_per_station:
                break
            w0 = h_start
            while w0 + window_s <= h_start + 3600.0:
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
                counts[sta_key] = counts.get(sta_key, 0) + 1
                w0 += window_s

    total = sum(counts.values())
    print(f"[noise_ex] {total} noise snippets -> {out_dir}")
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
        seed: int = 0,
) -> int:
    """Create NOISE-class graph events from real station noise snippets.

    Each generated event picks ``n_stations`` random stations, loads one
    of their pre-extracted noise windows, crops to ``T`` samples, and
    writes a dataset-compatible .npz + catalog entry.

    Parameters
    ----------
    noise_pool_dir
        Directory produced by :func:`extract_noise` (one .npz per
        station-window containing ``{'noise': (3, N)}``).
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

    # Index the noise pool: {station_key: [path, ...]}
    pool: dict = {}
    for fpath in glob.glob(os.path.join(noise_pool_dir, "*.npz")):
        fname = os.path.basename(fpath)
        sta_key = fname.split("_")[0]
        if sta_key in coords:
            pool.setdefault(sta_key, []).append(fpath)
    if len(pool) < 2:
        raise SystemExit(f"Too few stations in noise pool with known coordinates: {len(pool)}")
    print(f"[real_noise] {len(pool)} stations, "
          f"{sum(len(v) for v in pool.values())} snippets -> {n_events} graphs")

    pool_keys = sorted(pool.keys())
    rng = np.random.default_rng(seed)
    cat_path = os.path.join(out_dir, "catalog.jsonl")
    n_ok = 0

    with open(cat_path, "a") as cat:
        for i in range(n_events):
            n_sta = int(rng.integers(n_stations_range[0],
                                     min(n_stations_range[1], len(pool_keys)) + 1))
            chosen = rng.choice(pool_keys, size=n_sta, replace=False).tolist()

            data_rows, codes, stations_meta = [], [], []
            ok = True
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
            }
            cat.write(json.dumps(label) + "\n")
            n_ok += 1
            if (n_ok % 200 == 0):
                print(f"[real_noise] {n_ok}/{n_events} graphs written")

    print(f"[real_noise] {n_ok} real NOISE graphs -> {out_dir}")
    return n_ok
