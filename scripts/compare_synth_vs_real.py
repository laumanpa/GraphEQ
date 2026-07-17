#!/usr/bin/env python3
"""CLI: generate one synthetic event at a real station's exact coordinates,
filter it, and plot it next to a real recording from the same station — for
interactively tuning synthesis parameters (STF, Q, coda, site response, SNR)
against what the target signal class actually looks like in real data.

For DLF events, source parameters (hypocentre lat/lon, depth, magnitude,
origin time) are by default read from a real-DLF catalogue (--dlf-catalog,
tab-separated: date, time HHMM, nearest locality, magnitude, lat, lon,
depth_km — e.g. /home/plaumann/slink_qseek/template_matching/DLF_all.dat)
and pinned onto GenConfig, so the synthetic event reproduces one specific
real DLF's source geometry rather than a random draw from the class priors.
Use --list-events to see what's in the catalogue, --event-index to pick a
row. Everything pinned from the catalogue can still be overridden manually
--- --lat0/--lon0, --set mag_ranges.DLF=..., --filter-band, etc. all take
precedence over the catalogue (see precedence note on --set below).

Don't know which station to use? --list-stations (with --real-inventory) lists
inventory stations sorted by distance to the selected event; add
--check-availability (+ --real-sds-root) to also probe which of them
actually have data at the event time.

The real waveform itself still has to come from a waveform source, since the
catalogue only has hypocentres, not station recordings: either an SDS
archive (fetched + response-removed, --real-sds-root + --real-time) or a
local waveform file (--real-waveform-file). Both sides are filtered with the
*same* zero-phase Butterworth bandpass post-hoc (see bandpass_filter) so the
displayed spectra are directly comparable — response-removal pre-filtering
uses a separate, deliberately broad band (--real-response-band) so it does
not impose its own, differently-shaped cutoff on the real side.

Any GenConfig field can be overridden ad hoc via repeatable --set NAME=VALUE
— the same mechanism as scripts/compare_synthesis_configs.py, but for a
single run instead of a variant grid. Tuple fields: --set dlf_fres_hz=1,6 .
Per-class dict fields (mag_ranges, depth_ranges, clvd_frac, iso_frac):
--set mag_ranges.DLF=0,1.5 . Precedence (later wins): catalogue event <
--lat0/--lon0 flags < --set overrides.

Examples
--------
List the DLF catalogue, then rebuild entry #12 at station DEP01:

    python scripts/compare_synth_vs_real.py --list-events

    python scripts/compare_synth_vs_real.py \\
        --config configs/generate_dataset.yaml \\
        --event-index 12 \\
        --station DEP01 --real-inventory "/data/xml/*.xml" \\
        --real-sds-root /data/sds \\
        --filter-band 1 8 --seed 3 \\
        --set coda_g0_range=0.2,0.4 \\
        --out ./synth_vs_real.png

Local waveform file, explicit station coordinates, catalogue disabled:

    python scripts/compare_synth_vs_real.py \\
        --config configs/generate_dataset.yaml \\
        --no-catalog --station-lat 50.35 --station-lon 7.21 \\
        --real-waveform-file ./real_dlf_snippet.mseed --real-time 2019-05-12T03:14:00 \\
        --event-class DLF --filter-band 1 8

Re-run with different --set overrides and compare the saved PNGs — nothing
is written to disk except the plot, so this is safe to iterate quickly.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from grapheq._config import load, get
from grapheq.data.synthesis import GenConfig, generate_event, _RNG

CLASSES_OK = ("VT", "LF", "DLF", "HYBRID")

DEFAULT_DLF_CATALOG = "/home/plaumann/slink_qseek/template_matching/DLF_all.dat"


# ---------------------------------------------------------------------------
# Real-DLF catalogue: tab-separated date, time(HHMM), locality, magnitude,
# lat, lon, depth_km — one real event per line, no station information.
# ---------------------------------------------------------------------------

def load_dlf_catalog(path: str) -> list:
    events = []
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            parts = [c.strip() for c in line.rstrip("\n").split("\t")]
            if len(parts) < 7:
                continue
            date_s, time_s, loc, mag_s, lat_s, lon_s, depth_s = parts[:7]
            t = int(time_s)
            hh, mm = divmod(t, 100)
            time_iso = (f"{date_s[0:4]}-{date_s[4:6]}-{date_s[6:8]}"
                       f"T{hh:02d}:{mm:02d}:00")
            events.append({
                "date": date_s, "time": time_s, "location": loc,
                "magnitude": float(mag_s), "lat": float(lat_s),
                "lon": float(lon_s), "depth_km": float(depth_s),
                "time_iso": time_iso,
            })
    return events


def print_catalog(events: list) -> None:
    print(f"{'idx':>4}  {'date':<10} {'time':<5} {'locality':<24} "
          f"{'mag':>4} {'lat':>8} {'lon':>8} {'depth_km':>8}")
    for i, e in enumerate(events):
        print(f"{i:>4}  {e['date']:<10} {e['time']:<5} {e['location']:<24} "
              f"{e['magnitude']:>4.1f} {e['lat']:>8.4f} {e['lon']:>8.4f} "
              f"{e['depth_km']:>8.1f}")


# ---------------------------------------------------------------------------
# Station discovery: which inventory stations are closest to an event, and
# — the authoritative check — which of them actually have data in the SDS
# archive at the event time. A station listed in StationXML is not proof it
# was recording: metadata epochs can be wrong or simply not reflect an
# outage, so whenever an archive is available this always cross-checks
# against it rather than trusting the inventory alone.
# ---------------------------------------------------------------------------

def _sds_coverage(client, m: dict, t0: float, t1: float, probe_window_s: float) -> float:
    """Fraction of [t0, t1] actually present (not masked/missing) for station
    ``m`` on its worst component — a single sample landing inside a mostly
    empty window would otherwise pass as "available"."""
    from obspy import UTCDateTime
    try:
        st = client.get_waveforms(m["net"], m["sta"], m["loc"], m["band"] + "*",
                                  UTCDateTime(t0), UTCDateTime(t1))
        st.merge(method=1, fill_value=None)
    except Exception:
        return 0.0
    if not st:
        return 0.0
    fracs = []
    for tr in st:
        n_expected = max(int(round(probe_window_s * tr.stats.sampling_rate)), 1)
        data = tr.data
        n_valid = (int((~np.ma.getmaskarray(data)).sum())
                  if np.ma.isMaskedArray(data) else data.size)
        fracs.append(n_valid / n_expected)
    return min(fracs) if fracs else 0.0


def find_station_for_event(inventory_glob: str, ev_lat: float, ev_lon: float,
                           sds_root, time_iso, probe_window_s: float,
                           max_candidates: int = 15):
    """Return (station_key, lat, lon) of the nearest inventory station to the
    event — walking outward from nearest until one with sufficient SDS
    coverage is found, when ``sds_root`` is given. Returns None if none of
    the ``max_candidates`` nearest stations have usable data (or, without
    ``sds_root``, if the inventory has no stations at all)."""
    from grapheq.inference.io import read_inventory_meta
    from grapheq.data.schema import geodesic_dist_az

    _, stations = read_inventory_meta(inventory_glob)
    rows = []
    for key, m in stations.items():
        dist_m, _az = geodesic_dist_az(ev_lat, ev_lon, m["lat"], m["lon"])
        rows.append((key, m, dist_m))
    rows.sort(key=lambda r: r[2])
    candidates = rows[:max_candidates]
    if not candidates:
        return None

    if sds_root is None:
        key, m, _d = candidates[0]
        return key, m["lat"], m["lon"]

    if not time_iso:
        raise SystemExit("Checking --real-sds-root requires --real-time or "
                         "a catalogue event with an origin time.")
    from obspy import UTCDateTime
    from obspy.clients.filesystem.sds import Client as SDSClient
    try:
        client = SDSClient(sds_root)
    except OSError as exc:
        raise SystemExit(f"--real-sds-root: {exc}") from exc
    t_event = float(UTCDateTime(time_iso))
    t0 = t_event - 0.5 * probe_window_s
    t1 = t0 + probe_window_s
    for key, m, _dist in candidates:
        if _sds_coverage(client, m, t0, t1, probe_window_s) >= 0.9:
            return key, m["lat"], m["lon"]
    return None


def list_stations_for_event(inventory_glob: str, ev_lat: float, ev_lon: float,
                            sds_root, time_iso, probe_window_s: float,
                            max_stations: int) -> None:
    from grapheq.inference.io import read_inventory_meta
    from grapheq.data.schema import geodesic_dist_az

    _, stations = read_inventory_meta(inventory_glob)
    rows = []
    for key, m in stations.items():
        dist_m, az_rad = geodesic_dist_az(ev_lat, ev_lon, m["lat"], m["lon"])
        rows.append((key, m, dist_m / 1000.0, np.degrees(az_rad) % 360.0))
    rows.sort(key=lambda r: r[2])
    shown = rows[:max_stations]

    check_availability = sds_root is not None
    coverage = {}
    if check_availability:
        if not time_iso:
            raise SystemExit("Checking --real-sds-root requires --real-time or "
                             "a catalogue event with an origin time.")
        from obspy import UTCDateTime
        from obspy.clients.filesystem.sds import Client as SDSClient
        try:
            client = SDSClient(sds_root)
        except OSError as exc:
            raise SystemExit(f"--real-sds-root: {exc}") from exc
        t_event = float(UTCDateTime(time_iso))
        t0 = t_event - 0.5 * probe_window_s
        t1 = t0 + probe_window_s
        for key, m, _dist, _az in shown:
            coverage[key] = _sds_coverage(client, m, t0, t1, probe_window_s)

    hdr = f"{'station':<12} {'dist_km':>8} {'az_deg':>7}"
    if check_availability:
        hdr += "  sds_coverage"
    print(hdr)
    for key, _m, dist_km, az in shown:
        line = f"{key:<12} {dist_km:>8.1f} {az:>7.1f}"
        if check_availability:
            cov = coverage.get(key, 0.0)
            tag = "yes" if cov >= 0.9 else ("partial" if cov > 0.0 else "no")
            line += f"  {tag} ({cov * 100:.0f}%)"
        print(line)
    if len(rows) > max_stations:
        print(f"... ({len(rows) - max_stations} more within the inventory; "
              f"raise --max-stations to see them)")
    if not check_availability:
        print("[note] --real-sds-root not given — this only reflects inventory "
              "metadata, not actual data availability at the event time.")


# ---------------------------------------------------------------------------
# Generic GenConfig field overrides: --set name=value / --set dict.key=value
# ---------------------------------------------------------------------------

def _parse_scalar(raw: str):
    raw = raw.strip()
    low = raw.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _parse_value(raw: str):
    vals = [_parse_scalar(p) for p in raw.split(",")]
    return vals[0] if len(vals) == 1 else tuple(vals)


def apply_overrides(cfg: GenConfig, overrides) -> None:
    for item in overrides or []:
        if "=" not in item:
            raise SystemExit(f"--set expects name=value, got {item!r}")
        key, raw = item.split("=", 1)
        key = key.strip()
        value = _parse_value(raw)
        if "." in key:
            field, subkey = key.split(".", 1)
            if not hasattr(cfg, field):
                raise SystemExit(f"GenConfig has no field {field!r}")
            d = getattr(cfg, field)
            if not isinstance(d, dict):
                raise SystemExit(f"GenConfig.{field} is not a per-class dict field")
            d[subkey] = value
        else:
            if not hasattr(cfg, key):
                raise SystemExit(f"GenConfig has no field {key!r}")
            setattr(cfg, key, value)


# ---------------------------------------------------------------------------
# Real waveform loading
# ---------------------------------------------------------------------------

def load_real_from_sds(sds_root: str, inventory_glob: str, station_code: str,
                       time_iso: str, window_s: float, onset_frac: float,
                       target_sps: float, response_band, output_unit: str,
                       remove_response: bool):
    """Fetch + response-remove + resample only — no display bandpass here.

    ``response_band`` is deliberately broad and independent of the
    exploration ``--filter-band``: it only has to be wide enough that
    ``remove_response``'s water-level deconvolution stays stable.  The final
    bandpass (identical on both sides) is applied by the caller via
    ``bandpass_filter`` so response-removal's own frequency-domain taper
    doesn't impose a different, much steeper cutoff than what's applied to
    the synthetic trace (this was the cause of the two spectra looking
    inconsistently filtered).
    """
    from obspy import UTCDateTime
    from obspy.clients.filesystem.sds import Client as SDSClient
    from grapheq.inference.io import read_inventory_meta, load_window_streams

    inv, stations = read_inventory_meta(inventory_glob)
    key = station_code if station_code in stations else next(
        (k for k in stations if k.endswith("." + station_code)), None)
    if key is None:
        raise SystemExit(
            f"Station {station_code!r} not found in inventory "
            f"({len(stations)} available, e.g. {sorted(stations)[:10]}).")
    meta = stations[key]

    t_event = float(UTCDateTime(time_iso))
    t0 = t_event - onset_frac * window_s
    t1 = t0 + window_s

    try:
        client = SDSClient(sds_root)
    except OSError as exc:
        raise SystemExit(f"--real-sds-root: {exc}") from exc
    # zerophase=False here is irrelevant to the final result (this bandpass
    # only widens/stabilises before the caller's bandpass_filter narrows it
    # back down to --filter-band with a shared, known filter shape).
    streams = load_window_streams(
        client, inv, {key: meta}, t0, t1, target_sps, tuple(response_band),
        output_unit=output_unit, remove_response=remove_response,
        zerophase=False)
    if key not in streams:
        raise SystemExit(
            f"No usable waveform for {key} at {time_iso} "
            f"(gap, missing response, or no data in SDS for that window).")
    comps = streams[key]
    data = np.stack([comps[c].data.astype(np.float32) for c in ("Z", "N", "E")])
    dt = float(comps["Z"].stats.delta)
    return data, dt, float(meta["lat"]), float(meta["lon"])


def load_real_from_file(path: str, time_iso, window_s: float, onset_frac: float,
                        target_sps: float):
    """Load + detrend + resample only — display bandpass is applied by the
    caller via ``bandpass_filter``, identically to the synthetic side."""
    from obspy import read, UTCDateTime
    st = read(path)
    st.merge(method=1, fill_value=None)
    if time_iso:
        t_event = float(UTCDateTime(time_iso))
        t0 = t_event - onset_frac * window_s
        st.trim(UTCDateTime(t0), UTCDateTime(t0 + window_s))
    st.detrend("demean")
    st.detrend("linear")
    st.taper(0.02, type="cosine")
    for tr in st:
        if abs(tr.stats.sampling_rate - target_sps) > 1e-6:
            tr.resample(target_sps)
    comp_tr = {}
    for tr in st:
        c = tr.stats.channel[-1]
        c = {"1": "N", "2": "E"}.get(c, c)
        if c in ("Z", "N", "E"):
            comp_tr.setdefault(c, tr)
    missing = [c for c in ("Z", "N", "E") if c not in comp_tr]
    if missing:
        raise SystemExit(
            f"Waveform file is missing components {missing} "
            f"(found channels {[tr.stats.channel for tr in st]}).")
    data = np.stack([comp_tr[c].data.astype(np.float32) for c in ("Z", "N", "E")])
    dt = float(comp_tr["Z"].stats.delta)
    return data, dt


# ---------------------------------------------------------------------------
# Shared post-hoc filtering, applied identically to both the synthetic and
# the real trace (see module docstring for why this must be a single shared
# function rather than two differently-shaped filtering pipelines).
# ---------------------------------------------------------------------------

def bandpass_filter(data: np.ndarray, dt: float, flo: float, fhi: float,
                    order: int = 4) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    nyq = 0.5 / dt
    flo = max(flo, 1e-4)
    fhi = min(fhi, 0.98 * nyq)
    sos = butter(order, [flo / nyq, fhi / nyq], btype="band", output="sos")
    return np.stack([sosfiltfilt(sos, data[i]) for i in range(data.shape[0])]).astype(np.float32)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_comparison(t_syn, syn, t_real, real, dt_syn, dt_real, station_label,
                    filter_band, title, out_path, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(11, 8))
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 1.3], hspace=0.35, wspace=0.15)

    for i, c in enumerate(("Z", "N", "E")):
        ax_s = fig.add_subplot(gs[i, 0])
        ax_r = fig.add_subplot(gs[i, 1], sharey=ax_s)
        ax_s.plot(t_syn, syn[i], lw=0.8, color="#1f77b4")
        ax_r.plot(t_real, real[i], lw=0.8, color="#d62728")
        ax_s.set_ylabel(c, fontsize=9, fontweight="bold")
        if i == 0:
            ax_s.set_title("Synthetic", fontsize=10)
            ax_r.set_title(f"Real — {station_label}", fontsize=10)
        if i < 2:
            ax_s.set_xticklabels([])
            ax_r.set_xticklabels([])
        ax_s.tick_params(labelsize=8)
        ax_r.tick_params(labelsize=8)

    ax_spec = fig.add_subplot(gs[3, :])
    for arr, dt, name, color in ((syn, dt_syn, "synthetic", "#1f77b4"),
                                 (real, dt_real, "real", "#d62728")):
        z = arr[0]
        n = z.size
        freqs = np.fft.rfftfreq(n, d=dt)
        amp = np.abs(np.fft.rfft(z * np.hanning(n)))
        amp = amp / (amp.max() + 1e-12)
        ax_spec.semilogy(freqs, amp, lw=1.0, color=color, label=name)
    ax_spec.axvspan(filter_band[0], filter_band[1], color="grey", alpha=0.15,
                    label=f"filter band {filter_band[0]:.1f}-{filter_band[1]:.1f} Hz")
    ax_spec.set_xlim(0, max(filter_band[1] * 2.5, 10.0))
    ax_spec.set_xlabel("Frequency [Hz]")
    ax_spec.set_ylabel("norm. amplitude (Z)")
    ax_spec.legend(fontsize=8, loc="upper right")
    ax_spec.set_title("Amplitude spectrum comparison (Z component)", fontsize=10)

    fig.suptitle(title, fontsize=10)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"[done] saved {out_path}")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# One (event, station) comparison: build GenConfig, fetch/synthesize, filter,
# plot. Shared by the single-run path and --batch-n (see main()).
# ---------------------------------------------------------------------------

def build_cfg(args, lat0, lon0, window_s: float, real_noise_dir,
             catalog_event) -> GenConfig:
    cfg = GenConfig()
    if lat0 is not None:
        cfg.lat0 = lat0
    if lon0 is not None:
        cfg.lon0 = lon0
    cfg.window_s = window_s
    cfg.real_noise_dir = real_noise_dir
    cfg.class_weights = {args.event_class: 1.0}

    # Pin source parameters to the catalogue event (precedence: catalogue <
    # --lat0/--lon0 flags, applied above < --set, applied below).
    if catalog_event is not None:
        if lat0 is None and lon0 is None:
            cfg.lat0 = catalog_event["lat"]
            cfg.lon0 = catalog_event["lon"]
        cfg.mag_ranges["DLF"] = (catalog_event["magnitude"], catalog_event["magnitude"])
        depth_m = catalog_event["depth_km"] * 1000.0
        cfg.depth_ranges["DLF"] = (depth_m, depth_m)

    apply_overrides(cfg, args.overrides)
    return cfg


def synthesize_and_plot(args, cfg: GenConfig, store_id: str, engine, store,
                        station_key: str, station_lat: float, station_lon: float,
                        catalog_event, real_time, window_s: float, seed: int,
                        out_path: str, tag: str = "", show: bool = False) -> bool:
    """Fetch the real waveform, synthesize the matching event, filter both
    identically, and save the comparison plot to ``out_path``.

    Returns True on success. On any recoverable failure (missing real data,
    synthesis producing no traces) prints a warning prefixed with ``tag``
    and returns False, rather than raising — so a --batch-n run keeps going.
    """
    from grapheq.data.noise import RealNoisePool
    from pyrocko import gf, trace
    from pyrocko import moment_tensor as pmt
    from pyrocko import orthodrome as od

    try:
        if args.real_waveform_file:
            real_data, dt_real = load_real_from_file(
                args.real_waveform_file, real_time, window_s,
                args.real_onset_frac, args.target_sps)
        else:
            response_band = args.real_response_band or (
                0.05, min(0.45 * args.target_sps, 20.0))
            real_data, dt_real, _rlat, _rlon = load_real_from_sds(
                args.real_sds_root, args.real_inventory, station_key,
                real_time, window_s, args.real_onset_frac, args.target_sps,
                response_band, args.real_output_unit,
                not args.real_no_remove_response)
    except SystemExit as exc:
        print(f"[warn]{tag} real waveform unavailable ({exc}); skipping")
        return False

    noise_pool = RealNoisePool(cfg.real_noise_dir) if cfg.real_noise_dir else None
    rng = _RNG(np.random.default_rng(seed))
    result = generate_event(
        gf, pmt, od, trace, engine, store, store_id, cfg, rng, "preview",
        noise_pool=noise_pool,
        station_overrides=[{"sta": "REAL", "lat": station_lat, "lon": station_lon}],
        stf_family=args.stf_family)
    if result is None:
        print(f"[warn]{tag} synthesis produced no traces "
              f"(check GF store distance/depth range); skipping")
        return False
    syn_data, chan_codes, _sta_meta, dt_syn, label = result

    print(f"[synthetic]{tag} class={label['event_class']} mag={label['magnitude']:.2f} "
          f"depth_km={label['depth_m'] / 1000.0:.1f} snr_db={label['snr_db']:.1f} "
          f"t_star_s={label['t_star_s']:.3f}")
    print(f"[synthetic]{tag} stf={label['stf']}")
    print(f"[synthetic]{tag} coda_g0={label['coda_g0']:.2f} coda_qc={label['coda_qc']:.0f} "
          f"coda_gamma={label['coda_gamma']:.2f}")

    order = {c.split(".")[-1]: i for i, c in enumerate(chan_codes)}
    syn_zne = np.stack([syn_data[order[c]] for c in ("Z", "N", "E")])

    flo, fhi = args.filter_band
    syn_f = bandpass_filter(syn_zne, dt_syn, flo, fhi)
    real_f = bandpass_filter(real_data, dt_real, flo, fhi)

    def _norm(arr):
        return arr / (np.max(np.abs(arr)) + 1e-12)

    t_syn = np.arange(syn_f.shape[1]) * dt_syn
    t_real = np.arange(real_f.shape[1]) * dt_real

    loc_str = f"  ({catalog_event['location']})" if catalog_event else ""
    title = (f"{label['event_class']}  M{label['magnitude']:.1f}  "
            f"SNR{label['snr_db']:.0f}dB  filter={flo:.1f}-{fhi:.1f}Hz  "
            f"seed={seed}  station={station_key}{loc_str}")
    plot_comparison(t_syn, _norm(syn_f), t_real, _norm(real_f), dt_syn, dt_real,
                    station_key, args.filter_band, title, out_path, show=show)
    return True


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Synthetic-vs-real waveform preview at one station, for "
                    "tuning DLF/LF synthesis parameters.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    p.add_argument("--config", default=None,
                   help="YAML config for store_id/store_superdir/lat0/lon0/"
                        "real_noise_dir/window_s defaults "
                        "(see configs/generate_dataset.yaml).")
    p.add_argument("--store-id", default=None)
    p.add_argument("--store-superdir", default=None)
    p.add_argument("--lat0", type=float, default=None)
    p.add_argument("--lon0", type=float, default=None)
    p.add_argument("--real-noise-dir", default=None)
    p.add_argument("--event-class", default="DLF", choices=CLASSES_OK)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--window-s", type=float, default=None)
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="NAME=VALUE",
                   help="Override any GenConfig field, repeatable. "
                        "Tuples: --set dlf_fres_hz=1,6 . "
                        "Per-class dict fields: --set mag_ranges.DLF=0,1.5 . "
                        "Applied last, after the catalogue event and --lat0/--lon0.")

    f = p.add_argument_group("source-time function (STF)")
    f.add_argument("--stf-family", default=None,
                   help="Force this registered STF family (e.g. 'resonator', "
                        "'multimode', 'tremor', 'brune_spectral') instead of "
                        "drawing randomly from the class mixture. Its own "
                        "parameters (dlf_fres_hz, dlf_tau_s, ...) are still "
                        "sampled from cfg — narrow a range to one value via "
                        "--set for a fully deterministic STF, "
                        "e.g. --stf-family resonator --set dlf_fres_hz=4,4 "
                        "--set dlf_tau_s=3,3.")
    f.add_argument("--list-stf-families", action="store_true",
                   help="Print all registered STF family names and exit.")

    c = p.add_argument_group("real-DLF catalogue (source parameters, --event-class DLF only)")
    c.add_argument("--dlf-catalog", default=DEFAULT_DLF_CATALOG,
                   help="Tab-separated real-DLF catalogue: date, time(HHMM), "
                        "locality, magnitude, lat, lon, depth_km.")
    c.add_argument("--no-catalog", action="store_true",
                   help="Ignore the catalogue; use GenConfig's random "
                        "depth/magnitude priors instead (as before).")
    c.add_argument("--event-index", type=int, default=0,
                   help="0-based row in --dlf-catalog to reproduce.")
    c.add_argument("--list-events", action="store_true",
                   help="Print the catalogue with indices and exit.")

    g = p.add_argument_group("station identity (shared by synthetic target and real fetch)")
    g.add_argument("--station", default=None,
                   help="NET.STA or STA code — resolved via --real-inventory, "
                        "and required for --real-sds-root.")
    g.add_argument("--real-inventory", default=None,
                   help="StationXML glob, used to resolve --station -> lat/lon "
                        "and (with --real-sds-root) to fetch + response-remove.")
    g.add_argument("--station-lat", type=float, default=None,
                   help="Explicit station latitude — overrides inventory lookup; "
                        "required (with --station-lon) when using "
                        "--real-waveform-file without --real-inventory.")
    g.add_argument("--station-lon", type=float, default=None)
    g.add_argument("--list-stations", action="store_true",
                   help="List --real-inventory stations sorted by distance to "
                        "the selected event (--dlf-catalog/--event-index, or "
                        "--lat0/--lon0), then exit. Being listed in the "
                        "inventory does not mean a station was actually "
                        "recording at the event time (StationXML can carry "
                        "epochs the station was offline for) — so when "
                        "--real-sds-root is also given, each station is "
                        "additionally probed against the archive itself, "
                        "which is the only authoritative source; without it, "
                        "only distance/azimuth are shown.")
    g.add_argument("--max-stations", type=int, default=20,
                   help="Max rows printed by --list-stations.")
    g.add_argument("--probe-window-s", type=float, default=None,
                   help="Window length for the archive data probe (--list-stations "
                        "+ --real-sds-root). Defaults to the synthesis window_s "
                        "(same length the real comparison window would use).")

    r = p.add_argument_group("real event source (choose one)")
    r.add_argument("--real-sds-root", default=None)
    r.add_argument("--real-time", default=None,
                   help="Reference time (ISO) placed at --real-onset-frac into "
                        "the window. Defaults to the selected catalogue event's "
                        "origin time when --event-class DLF and a catalogue is "
                        "in use; otherwise required. For emergent DLF/tremor "
                        "signal without a sharp onset, any convenient pick near "
                        "signal start works.")
    r.add_argument("--real-waveform-file", default=None,
                   help="Local waveform file (any ObsPy-readable format) instead of SDS.")
    r.add_argument("--real-onset-frac", type=float, default=0.1,
                   help="Fraction into the window where --real-time is placed "
                        "(matches GenConfig.onset_frac_range convention).")
    r.add_argument("--real-output-unit", default="VEL", choices=["VEL", "DISP", "ACC"])
    r.add_argument("--real-no-remove-response", action="store_true")
    r.add_argument("--real-response-band", nargs=2, type=float, default=None,
                   metavar=("LO", "HI"),
                   help="Broad band for the response-removal water-level filter "
                        "(SDS path only) — deliberately independent of "
                        "--filter-band, see module docstring. Default: "
                        "(0.05, min(0.45*target_sps, 20.0)).")

    p.add_argument("--filter-band", nargs=2, type=float, default=[1.0, 8.0],
                   metavar=("LO", "HI"),
                   help="Bandpass applied identically (zero-phase Butterworth-4, "
                        "post-hoc) to BOTH the synthetic and the real trace, so "
                        "the two spectra are directly comparable.")
    p.add_argument("--target-sps", type=float, default=40.0)
    p.add_argument("--out", default="./synth_vs_real.png")
    p.add_argument("--show", action="store_true",
                   help="Also open an interactive window (needs a display).")

    b = p.add_argument_group("batch mode (many catalogue events, one plot each)")
    b.add_argument("--batch-n", type=int, default=None,
                   help="Process this many catalogue events starting at "
                        "--event-index, instead of a single run. For each "
                        "event, the nearest station with actual --real-sds-root "
                        "data is found automatically (see find_station_for_event) "
                        "— --station/--station-lat/--station-lon are ignored. "
                        "Requires --real-sds-root + --real-inventory + "
                        "--batch-out-dir (not --real-waveform-file, since each "
                        "event needs a different station's recording).")
    b.add_argument("--batch-out-dir", default=None,
                   help="Directory the per-event plots are written to "
                        "(event_<idx>_<station>.png), created if missing.")
    args = p.parse_args(argv)

    if args.list_stf_families:
        from grapheq import registry as _reg
        from grapheq.data import stf as _stf  # noqa: F401  (registers all built-ins)
        for name in sorted(_reg.list_names("stf")):
            print(name)
        return

    if args.stf_family:
        from grapheq import registry as _reg
        from grapheq.data import stf as _stf  # noqa: F401
        available = _reg.list_names("stf")
        if args.stf_family not in available:
            p.error(f"--stf-family {args.stf_family!r} not registered "
                    f"(available: {sorted(available)}).")

    use_catalog = args.event_class == "DLF" and not args.no_catalog
    if args.list_events:
        if not os.path.exists(args.dlf_catalog):
            p.error(f"--dlf-catalog not found: {args.dlf_catalog}")
        print_catalog(load_dlf_catalog(args.dlf_catalog))
        return

    catalog_event = None
    if use_catalog:
        if not os.path.exists(args.dlf_catalog):
            p.error(f"--dlf-catalog not found: {args.dlf_catalog} "
                    f"(pass --no-catalog to fall back to random DLF priors).")
        events = load_dlf_catalog(args.dlf_catalog)
        if not (0 <= args.event_index < len(events)):
            p.error(f"--event-index {args.event_index} out of range "
                    f"[0, {len(events) - 1}] for {args.dlf_catalog} "
                    f"(use --list-events to see all rows).")
        catalog_event = events[args.event_index]
        print(f"[catalog] #{args.event_index}: {catalog_event['date']} "
              f"{catalog_event['time']} near {catalog_event['location']!r} "
              f"M{catalog_event['magnitude']:.1f} "
              f"({catalog_event['lat']:.4f}, {catalog_event['lon']:.4f}) "
              f"depth={catalog_event['depth_km']:.1f} km")

    cfg_path = args.config or os.path.join(
        os.path.dirname(__file__), "..", "configs", "generate_dataset.yaml")
    file_cfg = load(cfg_path) if os.path.exists(cfg_path) else {}
    s = file_cfg.get("synthesis", {})

    store_id = get(s, "store_id", override=args.store_id, default=None)
    store_superdir = get(s, "store_superdir", override=args.store_superdir, default="./gf_stores")
    lat0 = get(s, "lat0", override=args.lat0, default=None)
    lon0 = get(s, "lon0", override=args.lon0, default=None)
    real_noise_dir = get(s, "real_noise_dir", override=args.real_noise_dir, default=None)
    window_s = get(s, "window_s", override=args.window_s, default=90.0)

    if args.list_stations:
        if not args.real_inventory:
            p.error("--real-inventory is required with --list-stations.")
        if catalog_event is not None:
            ev_lat, ev_lon = catalog_event["lat"], catalog_event["lon"]
        elif args.lat0 is not None and args.lon0 is not None:
            ev_lat, ev_lon = args.lat0, args.lon0
        else:
            p.error("--list-stations needs an event location: select a "
                    "--dlf-catalog event (--event-index) or pass "
                    "--lat0/--lon0 explicitly.")
        event_time = args.real_time or (catalog_event["time_iso"] if catalog_event else None)
        probe_s = args.probe_window_s or window_s
        list_stations_for_event(
            args.real_inventory, ev_lat, ev_lon, args.real_sds_root,
            event_time, probe_s, args.max_stations)
        return

    if store_id is None:
        p.error("store_id is required — set synthesis.store_id in --config or pass --store-id.")

    if args.batch_n:
        if not use_catalog:
            p.error("--batch-n requires the DLF catalogue "
                    "(--event-class DLF, no --no-catalog).")
        if not args.batch_out_dir:
            p.error("--batch-out-dir is required with --batch-n.")
        if not args.real_inventory or not args.real_sds_root:
            p.error("--batch-n requires --real-inventory and --real-sds-root "
                    "(a different station's data is fetched per event).")
        if args.real_waveform_file:
            p.error("--batch-n fetches a per-event station from --real-sds-root; "
                    "--real-waveform-file (one fixed file) doesn't apply here.")

        os.makedirs(args.batch_out_dir, exist_ok=True)
        events = load_dlf_catalog(args.dlf_catalog)
        lo, hi = args.event_index, min(args.event_index + args.batch_n, len(events))
        if lo >= hi:
            p.error(f"--event-index {lo} leaves nothing to process in a "
                    f"{len(events)}-row catalogue ({args.dlf_catalog}).")

        from pyrocko import gf
        print(f"[info] loading GF store {store_id!r} from {store_superdir!r} ...")
        engine = gf.LocalEngine(store_superdirs=[store_superdir])
        store = engine.get_store(store_id)
        probe_s = args.probe_window_s or window_s

        n_ok = 0
        for idx in range(lo, hi):
            ev = events[idx]
            tag = f" event#{idx}"
            print(f"[batch] event #{idx}: {ev['date']} {ev['time']} "
                  f"near {ev['location']!r} M{ev['magnitude']:.1f} "
                  f"({ev['lat']:.4f}, {ev['lon']:.4f}) depth={ev['depth_km']:.1f} km")
            try:
                found = find_station_for_event(
                    args.real_inventory, ev["lat"], ev["lon"], args.real_sds_root,
                    ev["time_iso"], probe_s)
            except SystemExit as exc:
                print(f"[warn]{tag} {exc}; skipping")
                continue
            if found is None:
                print(f"[warn]{tag} no nearby station with archive data found; skipping")
                continue
            station_key, st_lat, st_lon = found
            print(f"[batch]{tag} -> nearest available station: {station_key}")

            cfg = build_cfg(args, lat0, lon0, window_s, real_noise_dir, ev)
            safe_station = station_key.replace(".", "_")
            out_path = os.path.join(args.batch_out_dir,
                                    f"event_{idx:03d}_{safe_station}.png")
            ok = synthesize_and_plot(
                args, cfg, store_id, engine, store, station_key, st_lat, st_lon,
                ev, ev["time_iso"], window_s, args.seed + idx, out_path, tag=tag)
            if ok:
                n_ok += 1
        print(f"[done] {n_ok}/{hi - lo} plots written to {args.batch_out_dir}")
        return

    if not args.real_waveform_file and not args.real_sds_root:
        p.error("Provide either --real-sds-root (+ --real-time) or --real-waveform-file.")
    if args.real_sds_root and not args.station:
        p.error("--station is required with --real-sds-root.")

    # --- resolve station coordinates (shared by both sides) ----------------
    station_lat, station_lon = args.station_lat, args.station_lon
    station_label = args.station or "custom"
    if (station_lat is None or station_lon is None) and args.real_inventory:
        from grapheq.inference.io import read_inventory_meta
        _, inv_stations = read_inventory_meta(args.real_inventory)
        if args.station is None:
            p.error("--station is required when resolving coordinates from --real-inventory.")
        key = args.station if args.station in inv_stations else next(
            (k for k in inv_stations if k.endswith("." + args.station)), None)
        if key is None:
            p.error(f"Station {args.station!r} not in inventory "
                    f"({len(inv_stations)} available, e.g. {sorted(inv_stations)[:10]}).")
        station_lat = inv_stations[key]["lat"]
        station_lon = inv_stations[key]["lon"]
        station_label = key
    if station_lat is None or station_lon is None:
        p.error("Station coordinates unknown — pass --station-lat/--station-lon, "
                "or --station + --real-inventory.")

    print(f"[info] station {station_label} @ ({station_lat:.4f}, {station_lon:.4f})")

    real_time = None
    if not args.real_waveform_file:
        # The catalogue event's time has no relation to an arbitrary local
        # file's own timestamp, so it is NOT auto-filled for --real-waveform-file
        # (unlike the SDS path, where the catalogue time picks a window out of
        # a continuous archive that actually covers it) — only an explicit
        # --real-time trims a local file; otherwise the whole file is used as-is.
        real_time = args.real_time or (catalog_event["time_iso"] if catalog_event else None)
        if not real_time:
            p.error("--real-time is required (or select a --dlf-catalog event "
                    "that provides one).")
        if not args.real_inventory:
            p.error("--real-inventory is required with --real-sds-root.")

    from pyrocko import gf
    print(f"[info] loading GF store {store_id!r} from {store_superdir!r} ...")
    engine = gf.LocalEngine(store_superdirs=[store_superdir])
    store = engine.get_store(store_id)

    cfg = build_cfg(args, lat0, lon0, window_s, real_noise_dir, catalog_event)
    ok = synthesize_and_plot(
        args, cfg, store_id, engine, store, args.station or station_label,
        station_lat, station_lon, catalog_event, real_time, window_s,
        args.seed, args.out, show=args.show)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
