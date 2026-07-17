#!/usr/bin/env -S python -m marimo edit --sandbox
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.23.3",
#     "numpy",
#     "matplotlib",
#     "obspy",
#     "pyrocko",
#     "seisbench",
# ]
# ///
"""Real-data DLF event browser + picker-detectability explorer.

Pick a time window that contains one or more catalogued DLF events, load the
waveforms at every station in the inventory, inspect them, then zoom into a
single station and check whether classic STA/LTA (Pyrocko) or a pretrained
PhaseNet (SeisBench) picker would actually flag the event, under a variable
bandpass.

Run with:
    marimo edit --sandbox notebooks/dlf_picking_explorer.py
(uv installs the pinned dependencies above into an isolated sandbox venv.)
"""

import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell
def _():
    import functools
    from datetime import timedelta, timezone

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from obspy import UTCDateTime
    from obspy.clients.filesystem.sds import Client as SDSClient

    return SDSClient, UTCDateTime, functools, mo, np, plt, timedelta, timezone


@app.cell
def _(functools):
    # PhaseNet is loaded lazily (first "Run picking" click) and cached for the
    # rest of the session -- this cell only re-executes if the kernel
    # restarts, so the cache survives every slider/button interaction.
    @functools.lru_cache(maxsize=1)
    def load_phasenet():
        import seisbench.models as sbm
        return sbm.PhaseNet.from_pretrained("original")

    return (load_phasenet,)


@app.cell
def _(mo):
    mo.md("""
    # DLF event browser & picker detectability

    1. Pick a time window that contains one or more catalogued DLF events
       and load the waveforms at every station (does **not** re-fetch
       automatically -- press **Load**).
    2. Pick a single station, apply a bandpass, and run STA/LTA or
       PhaseNet on it to see whether the event would actually trigger a
       pick (does **not** re-run automatically -- press **Run picking**).
    """)
    return


@app.cell
def _(mo):
    w_catalog_path = mo.ui.text(
        value="/home/plaumann/slink_qseek/template_matching/DLF_all.dat",
        label="DLF catalog (.dat)", full_width=True,
    )
    w_cluster_gap_min = mo.ui.slider(2, 60, step=1, value=10, show_value=True,
                                     label="cluster gap [min] (events closer than this are one window)")
    return w_catalog_path, w_cluster_gap_min


@app.cell
def _(mo, w_catalog_path, w_cluster_gap_min):
    mo.hstack([w_catalog_path, w_cluster_gap_min], gap=1.5)
    return


@app.cell
def _(timedelta, timezone, w_catalog_path, w_cluster_gap_min):
    from datetime import datetime as _datetime

    def _parse_dlf_catalog(path):
        # Tab-separated, no header: YYYYMMDD, HHMM, locality, mag, lat, lon,
        # depth_km (Hensch et al. DLF catalogue). A few rows (mostly recent
        # ones) have the date and time space-separated inside column 0
        # instead of tab-separated -- handled the same way as
        # grapheq.inference.catalog.load_catalog's .dat branch.
        events = []
        try:
            fh = open(path, encoding="utf-8-sig")
        except OSError as e:
            return [], str(e)
        with fh:
            for line in fh:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                cols = [c.strip() for c in line.split("\t")]
                if len(cols) < 2:
                    continue
                date_s, time_s = cols[0].strip(), cols[1].strip().zfill(4)
                # Normally: col0=date, col1=time, col2=loc, col3=mag, ...
                # A few rows (mostly recent) instead pack "date time" into
                # col0 alone, which shifts every following field left by one.
                offset = 2
                if len(date_s) > 8:
                    parts2 = date_s.split()
                    if len(parts2) >= 2:
                        date_s, time_s = parts2[0], parts2[1].zfill(4)
                        offset = 1
                    else:
                        date_s = date_s[:8]
                if len(date_s) != 8 or not date_s.isdigit():
                    continue
                loc = cols[offset].strip() if len(cols) > offset else ""
                try:
                    mag = float(cols[offset + 1]) if len(cols) > offset + 1 and cols[offset + 1] else None
                    lat = float(cols[offset + 2]) if len(cols) > offset + 2 and cols[offset + 2] else None
                    lon = float(cols[offset + 3]) if len(cols) > offset + 3 and cols[offset + 3] else None
                    depth = float(cols[offset + 4]) if len(cols) > offset + 4 and cols[offset + 4] else None
                except ValueError:
                    mag = lat = lon = depth = None
                try:
                    dt = _datetime(int(date_s[:4]), int(date_s[4:6]), int(date_s[6:8]),
                                   int(time_s[:2]), int(time_s[2:4]), tzinfo=timezone.utc)
                except ValueError:
                    continue
                events.append({"time": dt, "epoch": dt.timestamp(), "loc": loc,
                              "mag": mag, "lat": lat, "lon": lon, "depth_km": depth})
        events.sort(key=lambda e: e["time"])
        return events, None

    def _cluster(events, gap_min):
        if not events:
            return []
        gap = timedelta(minutes=gap_min)
        clusters = [[events[0]]]
        for e in events[1:]:
            if e["time"] - clusters[-1][-1]["time"] <= gap:
                clusters[-1].append(e)
            else:
                clusters.append([e])
        return clusters

    dlf_events, dlf_catalog_error = _parse_dlf_catalog(w_catalog_path.value)
    dlf_clusters = _cluster(dlf_events, w_cluster_gap_min.value)
    return dlf_catalog_error, dlf_clusters, dlf_events


@app.cell
def _(dlf_catalog_error, dlf_clusters, dlf_events, mo):
    if dlf_catalog_error is not None:
        window_picker = mo.md(f"**Could not read catalog:** `{dlf_catalog_error}`")
        w_window = None
    elif not dlf_clusters:
        window_picker = mo.md("_No events parsed from this catalog._")
        w_window = None
    else:
        def _label(c):
            t0, t1 = c[0]["time"], c[-1]["time"]
            mags = [e["mag"] for e in c if e["mag"] is not None]
            locs = sorted({e["loc"] for e in c if e["loc"]})
            mag_s = f"M{min(mags):.1f}-{max(mags):.1f}" if mags else "M?"
            loc_s = ", ".join(locs[:3]) + ("…" if len(locs) > 3 else "")
            span = f"{t0:%H:%M}" if t0 == t1 else f"{t0:%H:%M}–{t1:%H:%M}"
            return f"{t0:%Y-%m-%d} {span} UTC · {len(c)} event(s) · {mag_s} · {loc_s}"

        _options = {_label(c): i for i, c in enumerate(dlf_clusters)}
        w_window = mo.ui.dropdown(options=_options, value=next(iter(_options)),
                                  label=f"time window ({len(dlf_clusters)} found in "
                                        f"{len(dlf_events)} events)", full_width=True)
        window_picker = w_window
    window_picker
    return (w_window,)


@app.cell
def _(dlf_clusters, mo, w_window):
    def _fmt(v, spec):
        return "" if v is None else format(v, spec)

    def _event_row(e):
        return (f"| {e['time']:%Y-%m-%d %H:%M} | {e['loc']} | {_fmt(e['mag'], '.1f')} | "
               f"{_fmt(e['lat'], '.3f')}, {_fmt(e['lon'], '.3f')} | {_fmt(e['depth_km'], '.1f')} |")

    if w_window is None or w_window.value is None:
        cluster_sel = []
        cluster_md = mo.md("_No window selected._")
    else:
        cluster_sel = dlf_clusters[w_window.value]
        _rows = "\n".join(_event_row(e) for e in cluster_sel)
        cluster_md = mo.md(
            "| time (UTC) | locality | mag | lat, lon | depth [km] |\n"
            "| --- | --- | --- | --- | --- |\n" + _rows
        )
    cluster_md
    return (cluster_sel,)


@app.cell
def _(mo):
    w_sds_root = mo.ui.text(
        value="/home/plaumann/slink_qseek/eifel_data_2015-2019_sds",
        label="SDS root", full_width=True,
    )
    w_inventory_glob = mo.ui.text(
        value="/home/plaumann/slink_qseek/metadata2_fixed_start/*.xml",
        label="inventory glob", full_width=True,
    )
    w_pad_min = mo.ui.slider(0.0, 10.0, step=0.5, value=2.0, show_value=True,
                             label="context padding [min] around the event window")
    w_target_sps = mo.ui.slider(10.0, 100.0, step=5.0, value=40.0, show_value=True,
                                label="target sampling rate [Hz]")
    w_remove_response = mo.ui.checkbox(value=True, label="remove instrument response")
    w_output_unit = mo.ui.dropdown(options=["VEL", "DISP", "ACC"], value="VEL", label="output unit")
    w_load = mo.ui.run_button(label="▶ Load waveforms at all stations")
    return (
        w_inventory_glob,
        w_load,
        w_output_unit,
        w_pad_min,
        w_remove_response,
        w_sds_root,
        w_target_sps,
    )


@app.cell
def _(
    mo,
    w_inventory_glob,
    w_load,
    w_output_unit,
    w_pad_min,
    w_remove_response,
    w_sds_root,
    w_target_sps,
):
    mo.vstack([
        mo.hstack([w_sds_root], widths="equal"),
        mo.hstack([w_inventory_glob], widths="equal"),
        mo.hstack([w_pad_min, w_target_sps, w_remove_response, w_output_unit], gap=1.5),
        w_load,
    ])
    return


@app.cell
def _(
    SDSClient,
    UTCDateTime,
    cluster_sel,
    mo,
    np,
    w_inventory_glob,
    w_load,
    w_output_unit,
    w_pad_min,
    w_remove_response,
    w_sds_root,
    w_target_sps,
):
    mo.stop(
        not w_load.value,
        mo.md("_Click **Load waveforms at all stations** above to fetch the selected window._"),
    )
    mo.stop(not cluster_sel, mo.md("_No event window selected._"))

    def _read_inventory_meta(inventory_glob, channel_priority=("HH", "BH", "EH", "SH")):
        # Mirrors grapheq.inference.io.read_inventory_meta, copied so this
        # notebook doesn't need the (torch-heavy) grapheq.inference package.
        import glob as _glob
        import os as _os
        from obspy import read_inventory
        if _os.path.isdir(inventory_glob):
            inventory_glob = _os.path.join(inventory_glob.rstrip("/"), "*.xml")
        paths = sorted(_glob.glob(inventory_glob))
        if not paths:
            raise RuntimeError(f"No StationXML found at {inventory_glob}")
        inv = read_inventory(paths[0])
        for p in paths[1:]:
            inv += read_inventory(p)
        stations = {}
        for net in inv:
            for sta in net:
                key = f"{net.code}.{sta.code}"
                groups = {}
                for ch in sta.channels:
                    band = ch.code[:2]
                    groups.setdefault((ch.location_code, band), set()).add(ch.code[-1])
                chosen = None
                for band in channel_priority:
                    for (loc, b), comps in groups.items():
                        if b != band:
                            continue
                        if "Z" in comps and (({"N", "E"} <= comps) or ({"1", "2"} <= comps)):
                            chosen = (loc, band)
                            break
                    if chosen:
                        break
                if chosen is None:
                    continue
                stations[key] = {"net": net.code, "sta": sta.code,
                                 "lat": float(sta.latitude), "lon": float(sta.longitude),
                                 "loc": chosen[0], "band": chosen[1]}
        return inv, stations

    def _haversine_km(lat1, lon1, lat2, lon2):
        R = 6371.0
        p1, p2 = np.radians(lat1), np.radians(lat2)
        dphi, dlmb = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
        a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
        return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    load_error = None
    stations_data = {}
    win_t0 = win_t1 = None
    try:
        inv, stations = _read_inventory_meta(w_inventory_glob.value)
        client = SDSClient(w_sds_root.value)

        pad_s = w_pad_min.value * 60.0
        win_t0 = min(e["epoch"] for e in cluster_sel) - pad_s
        win_t1 = max(e["epoch"] for e in cluster_sel) + pad_s

        ev_lats = [e["lat"] for e in cluster_sel if e["lat"] is not None]
        ev_lons = [e["lon"] for e in cluster_sel if e["lon"] is not None]
        centroid = (float(np.mean(ev_lats)), float(np.mean(ev_lons))) if ev_lats else None

        t0u, t1u = UTCDateTime(win_t0), UTCDateTime(win_t1)
        target_sps = w_target_sps.value
        nyq = 0.5 * target_sps

        for key, m in stations.items():
            try:
                _st = client.get_waveforms(m["net"], m["sta"], m["loc"], m["band"] + "*", t0u, t1u)
            except Exception:
                continue
            if len(_st) == 0:
                continue
            _st.merge(method=1, fill_value=0)
            try:
                _st.detrend("demean")
                _st.detrend("linear")
                _st.taper(0.02, type="cosine")
                if w_remove_response.value:
                    pre_filt = (0.05, 0.1, 0.9 * nyq, 0.95 * nyq)
                    try:
                        _st.remove_response(inventory=inv, output=w_output_unit.value,
                                            pre_filt=pre_filt, water_level=60,
                                            zero_mean=False, taper=False)
                    except Exception:
                        continue
                for tr in _st:
                    if abs(tr.stats.sampling_rate - target_sps) > 1e-6:
                        tr.resample(target_sps)
                try:
                    _st.rotate("->ZNE", inventory=inv)
                except Exception:
                    pass
            except Exception:
                continue

            comp_tr = {}
            for tr in _st:
                c = tr.stats.channel[-1]
                if c in ("Z", "N", "E"):
                    comp_tr[c] = tr
            if "N" not in comp_tr and "1" in {t.stats.channel[-1] for t in _st}:
                for tr in _st:
                    if tr.stats.channel[-1] == "1":
                        comp_tr["N"] = tr
                    if tr.stats.channel[-1] == "2":
                        comp_tr["E"] = tr
            if not all(c in comp_tr for c in ("Z", "N", "E")):
                continue

            dist_km = _haversine_km(centroid[0], centroid[1], m["lat"], m["lon"]) if centroid else None
            stations_data[key] = {**comp_tr, "lat": m["lat"], "lon": m["lon"], "dist_km": dist_km}
    except Exception as e:
        load_error = f"{type(e).__name__}: {e}"

    n_loaded = len(stations_data)
    return load_error, n_loaded, stations_data, win_t0, win_t1


@app.cell
def _(load_error, mo, n_loaded, win_t0, win_t1):
    from obspy import UTCDateTime as _UTC
    if load_error is not None:
        load_status = mo.md(f"**Load failed:** `{load_error}`")
    elif win_t0 is None:
        load_status = mo.md("")
    elif n_loaded == 0:
        load_status = mo.md(
            f"_No station had data for {_UTC(win_t0)} – {_UTC(win_t1)}. "
            f"Check the SDS root / inventory paths, or pick a window inside the archive's coverage._"
        )
    else:
        load_status = mo.md(
            f"**{n_loaded} station(s)** loaded for `{_UTC(win_t0)}` – `{_UTC(win_t1)}`."
        )
    load_status
    return


@app.cell
def _(mo):
    w_display_comp = mo.ui.radio(options=["Z", "N", "E"], value="Z", inline=True, label="component")
    w_display_comp
    return (w_display_comp,)


@app.cell
def _(cluster_sel, mo, np, plt, stations_data, w_display_comp, win_t0):
    if not stations_data:
        section_output = mo.md("_Load waveforms above to see the record section._")
    else:
        _rows = sorted(stations_data.items(),
                       key=lambda kv: (kv[1]["dist_km"] is None, kv[1]["dist_km"] or 0.0))
        fig3, ax3 = plt.subplots(figsize=(10, 0.35 * len(_rows) + 1.5))
        _labels = []
        for _i, (_key, _d) in enumerate(_rows):
            _tr = _d[w_display_comp.value]
            _t = _tr.times() + (_tr.stats.starttime.timestamp - win_t0)
            _y = _tr.data.astype(float)
            _peak = np.max(np.abs(_y))
            _y = _y / _peak if _peak > 0 else _y
            ax3.plot(_t, _y * 0.9 + _i, color="tab:blue", lw=0.6)
            dist_s = f"{_d['dist_km']:.0f} km" if _d["dist_km"] is not None else "?"
            _labels.append(f"{_key} ({dist_s})")
        for _e in cluster_sel:
            ax3.axvline(_e["epoch"] - win_t0, color="tab:red", ls="--", lw=1.0, alpha=0.8)
        ax3.set_yticks(range(len(_rows)))
        ax3.set_yticklabels(_labels, fontsize=8)
        ax3.set_xlabel("time [s] since window start")
        ax3.set_title(f"record section — component {w_display_comp.value} "
                      f"(red dashed = catalogued DLF origin time)")
        fig3.tight_layout()
        section_output = fig3
    section_output
    return


@app.cell
def _(mo, stations_data):
    if not stations_data:
        w_pick_station = None
        station_picker = mo.md("_Load waveforms above to select a station._")
    else:
        _rows = sorted(stations_data.items(),
                       key=lambda kv: (kv[1]["dist_km"] is None, kv[1]["dist_km"] or 0.0))
        _options = {
            (f"{k} ({d['dist_km']:.0f} km)" if d["dist_km"] is not None else k): k
            for k, d in _rows
        }
        w_pick_station = mo.ui.dropdown(options=_options, value=next(iter(_options)),
                                        label="station")
        station_picker = w_pick_station
    station_picker
    return (w_pick_station,)


@app.cell
def _(mo):
    w_bp_lo = mo.ui.slider(0.1, 19.0, step=0.1, value=1.0, show_value=True, label="bandpass lo [Hz]")
    w_bp_hi = mo.ui.slider(0.2, 20.0, step=0.1, value=8.0, show_value=True, label="bandpass hi [Hz]")
    mo.hstack([w_bp_lo, w_bp_hi], gap=1.5)
    return w_bp_hi, w_bp_lo


@app.cell
def _(mo, plt, stations_data, w_bp_hi, w_bp_lo, w_pick_station, win_t0):
    if not stations_data or w_pick_station is None or w_pick_station.value is None:
        bp_preview = mo.md("")
    else:
        _d = stations_data[w_pick_station.value]
        fig4, axes4 = plt.subplots(3, 1, figsize=(9, 4.5), sharex=True)
        for _ax, _comp in zip(axes4, ("Z", "N", "E")):
            _tr = _d[_comp].copy()
            _lo, _hi = w_bp_lo.value, w_bp_hi.value
            if _lo < _hi:
                _tr.filter("bandpass", freqmin=_lo, freqmax=_hi, corners=4, zerophase=True)
            _t = _tr.times() + (_tr.stats.starttime.timestamp - win_t0)
            _ax.plot(_t, _tr.data, color="tab:blue", lw=0.7)
            _ax.set_ylabel(_comp)
        axes4[-1].set_xlabel("time [s] since window start")
        axes4[0].set_title(f"{w_pick_station.value} — bandpass [{w_bp_lo.value:.1f}, {w_bp_hi.value:.1f}] Hz")
        fig4.tight_layout()
        bp_preview = fig4
    bp_preview
    return


@app.cell
def _(mo):
    mo.md("""
    | method | notes |
    | --- | --- |
    | `sta_lta` | Pyrocko `Trace.sta_lta_centered` per component (short-window average centered on a long-window average, scaled to `[0, 1]`); a classic on/off threshold trigger is applied to the resulting characteristic function. |
    | `phasenet` | Pretrained PhaseNet (SeisBench, `"original"` weights) run on the 3-component stream; picks are P/S detections above the probability threshold. |
    """)
    return


@app.cell
def _(mo):
    w_pick_method = mo.ui.dropdown(options=["sta_lta", "phasenet"], value="sta_lta", label="picking method")
    w_sta_s = mo.ui.slider(0.2, 5.0, step=0.1, value=1.0, show_value=True, label="STA [s]")
    w_lta_s = mo.ui.slider(2.0, 60.0, step=1.0, value=10.0, show_value=True, label="LTA [s]")
    w_trig_on = mo.ui.slider(0.05, 1.0, step=0.01, value=0.4, show_value=True, label="trigger ON")
    w_trig_off = mo.ui.slider(0.01, 0.5, step=0.01, value=0.15, show_value=True, label="trigger OFF")
    w_pn_threshold = mo.ui.slider(0.05, 0.95, step=0.05, value=0.3, show_value=True, label="P/S probability threshold")
    w_run_pick = mo.ui.run_button(label="▶ Run picking")
    return (
        w_lta_s,
        w_pick_method,
        w_pn_threshold,
        w_run_pick,
        w_sta_s,
        w_trig_off,
        w_trig_on,
    )


@app.cell
def _(
    mo,
    w_lta_s,
    w_pick_method,
    w_pn_threshold,
    w_run_pick,
    w_sta_s,
    w_trig_off,
    w_trig_on,
):
    _params = {
        "sta_lta": [w_sta_s, w_lta_s, w_trig_on, w_trig_off],
        "phasenet": [w_pn_threshold],
    }
    mo.vstack([w_pick_method, mo.hstack(_params[w_pick_method.value], gap=1.5), w_run_pick])
    return


@app.cell
def _(
    cluster_sel,
    load_phasenet,
    mo,
    np,
    stations_data,
    w_bp_hi,
    w_bp_lo,
    w_lta_s,
    w_pick_method,
    w_pick_station,
    w_pn_threshold,
    w_run_pick,
    w_sta_s,
    w_trig_off,
    w_trig_on,
    win_t0,
):
    mo.stop(not w_run_pick.value, mo.md("_Click **Run picking** above to apply the selected method to the "
                                        "selected station with the current bandpass._"))
    mo.stop(not stations_data or w_pick_station is None or w_pick_station.value is None,
           mo.md("_Load waveforms and select a station first._"))

    pick_error = None
    pick_result = None
    match_rows = []
    try:
        _d = stations_data[w_pick_station.value]
        _lo, _hi = w_bp_lo.value, w_bp_hi.value
        filt = {}
        for _comp in ("Z", "N", "E"):
            _tr = _d[_comp].copy()
            if _lo < _hi:
                _tr.filter("bandpass", freqmin=_lo, freqmax=_hi, corners=4, zerophase=True)
            filt[_comp] = _tr

        if w_pick_method.value == "sta_lta":
            import pyrocko.trace as ptrace

            def _to_pyrocko(tr):
                return ptrace.Trace(network=tr.stats.network, station=tr.stats.station,
                                    location=tr.stats.location, channel=tr.stats.channel,
                                    tmin=tr.stats.starttime.timestamp, deltat=tr.stats.delta,
                                    ydata=tr.data.astype(float))

            def _trigger_onset(cf, times, thr_on, thr_off):
                picks = []
                triggered = False
                on_t = None
                for i in range(len(cf)):
                    if not triggered and cf[i] >= thr_on:
                        triggered = True
                        on_t = times[i]
                    elif triggered and cf[i] < thr_off:
                        triggered = False
                        picks.append(on_t)
                if triggered:
                    picks.append(on_t)
                return picks

            curves = {}
            all_picks = []
            for _comp in ("Z", "N", "E"):
                ptr = _to_pyrocko(filt[_comp])
                ptr.sta_lta_centered(w_sta_s.value, w_lta_s.value, scalingmethod=1)
                cf = ptr.ydata
                times = ptr.tmin + np.arange(len(cf)) * ptr.deltat - win_t0
                onsets = _trigger_onset(cf, times, w_trig_on.value, w_trig_off.value)
                curves[_comp] = (times, cf)
                for on_t in onsets:
                    all_picks.append({"comp": _comp, "phase": "trig", "time": on_t, "value": None})
            pick_result = {"method": "sta_lta", "curves": curves, "picks": all_picks, "probs": None}

        else:
            import concurrent.futures
            from obspy import Stream

            # seisbench's annotate()/classify() call asyncio.run() internally,
            # which raises "cannot be called from a running event loop" when
            # invoked directly from a marimo cell (marimo's kernel already
            # runs on its own asyncio loop). Running them in a plain thread
            # sidesteps that -- the thread has no event loop of its own, so
            # their internal asyncio.run() is free to create one.
            def _run_in_thread(fn, *a, **kw):
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                    return ex.submit(fn, *a, **kw).result()

            model = load_phasenet()
            _st = Stream([filt["Z"], filt["N"], filt["E"]])
            ann = _run_in_thread(model.annotate, _st)
            probs = {}
            for _tr in ann:
                phase = _tr.stats.channel.split("_")[-1]
                if phase == "N":
                    continue
                t = _tr.times() + (_tr.stats.starttime.timestamp - win_t0)
                probs[phase] = (t, _tr.data)
            out = _run_in_thread(model.classify, _st, P_threshold=w_pn_threshold.value,
                                 S_threshold=w_pn_threshold.value)
            all_picks = [{"comp": None, "phase": p.phase,
                         "time": float(p.peak_time.timestamp) - win_t0,
                         "value": float(p.peak_value)} for p in out.picks]
            pick_result = {"method": "phasenet", "curves": None, "picks": all_picks, "probs": probs}

        # Nearest pick to each catalogued event, for a direct detectability read-out.
        for _e in cluster_sel:
            _et = _e["epoch"] - win_t0
            if pick_result["picks"]:
                _nearest = min(pick_result["picks"], key=lambda p: abs(p["time"] - _et))
                match_rows.append({"event_time": _e["time"], "event_loc": _e["loc"],
                                   "delta_s": _nearest["time"] - _et, "phase": _nearest["phase"],
                                   "comp": _nearest["comp"], "value": _nearest["value"]})
            else:
                match_rows.append({"event_time": _e["time"], "event_loc": _e["loc"],
                                   "delta_s": None, "phase": None, "comp": None, "value": None})
    except Exception as e:
        pick_error = f"{type(e).__name__}: {e}"
    return match_rows, pick_error, pick_result


@app.cell
def _(mo, pick_error, pick_result):
    if pick_error is not None:
        pick_status = mo.md(f"**Picking failed:** `{pick_error}`")
    elif pick_result is None:
        pick_status = mo.md("")
    elif not pick_result["picks"]:
        pick_status = mo.md(f"_`{pick_result['method']}` found **no picks** in this window at the current settings._")
    else:
        pick_status = mo.md(f"`{pick_result['method']}` found **{len(pick_result['picks'])} pick(s)**.")
    pick_status
    return


@app.cell
def _(mo, pick_result, plt, stations_data, w_pick_station, win_t0):
    if pick_result is None or w_pick_station is None or w_pick_station.value is None:
        pick_plot = mo.md("")
    else:
        _d = stations_data[w_pick_station.value]

        def _trel(tr):
            return tr.times() + (tr.stats.starttime.timestamp - win_t0)

        if pick_result["method"] == "sta_lta":
            fig5, axes5 = plt.subplots(3, 2, figsize=(11, 5.5), sharex="col")
            for _row, _comp in enumerate(("Z", "N", "E")):
                _tr = _d[_comp]
                axes5[_row, 0].plot(_trel(_tr), _tr.data, color="tab:blue", lw=0.6)
                axes5[_row, 0].set_ylabel(_comp)
                _ct, _cf = pick_result["curves"][_comp]
                axes5[_row, 1].plot(_ct, _cf, color="tab:purple", lw=0.8)
                for _p in pick_result["picks"]:
                    if _p["comp"] == _comp:
                        for _ax in axes5[_row]:
                            _ax.axvline(_p["time"], color="tab:orange", lw=1.2)
            axes5[0, 0].set_title("filtered waveform")
            axes5[0, 1].set_title("STA/LTA characteristic function")
            axes5[-1, 0].set_xlabel("time [s] since window start")
            axes5[-1, 1].set_xlabel("time [s] since window start")
            fig5.tight_layout()
            pick_plot = fig5
        else:
            fig5, axes5 = plt.subplots(4, 1, figsize=(10, 6), sharex=True)
            for _ax, _comp in zip(axes5[:3], ("Z", "N", "E")):
                _tr = _d[_comp]
                _ax.plot(_trel(_tr), _tr.data, color="tab:blue", lw=0.6)
                _ax.set_ylabel(_comp)
            for _phase, _color in (("P", "tab:blue"), ("S", "tab:red")):
                if pick_result["probs"] and _phase in pick_result["probs"]:
                    _pt, _pv = pick_result["probs"][_phase]
                    axes5[3].plot(_pt, _pv, color=_color, lw=1.0, label=_phase)
            axes5[3].axhline(0.0, color="0.8", lw=0.5)
            axes5[3].set_ylabel("P(phase)")
            axes5[3].legend(loc="upper right", fontsize=8)
            for _p in pick_result["picks"]:
                _color = "tab:blue" if _p["phase"] == "P" else "tab:red"
                for _ax in axes5:
                    _ax.axvline(_p["time"], color=_color, lw=1.2, alpha=0.8)
            axes5[0].set_title("waveform (bandpassed) + PhaseNet P/S probability")
            axes5[-1].set_xlabel("time [s] since window start")
            fig5.tight_layout()
            pick_plot = fig5
    pick_plot
    return


@app.cell
def _(match_rows, mo, pick_result):
    def _fmt_delta(v):
        return "no pick" if v is None else f"{v:+.1f} s"

    def _fmt_val(v):
        return "" if v is None else f"{v:.2f}"

    def _match_row(r):
        return (f"| {r['event_time']:%Y-%m-%d %H:%M} | {r['event_loc']} | {_fmt_delta(r['delta_s'])} | "
               f"{r['phase'] or ''} | {r['comp'] or ''} | {_fmt_val(r['value'])} |")

    if pick_result is None or not match_rows:
        match_md = mo.md("")
    else:
        _rows = "\n".join(_match_row(r) for r in match_rows)
        match_md = mo.md(
            "**Nearest pick vs. catalogued origin time** (negative Δt = pick before origin time):\n\n"
            "| event | locality | Δt to nearest pick | phase | comp | confidence |\n"
            "| --- | --- | --- | --- | --- | --- |\n" + _rows
        )
    match_md
    return


if __name__ == "__main__":
    app.run()
