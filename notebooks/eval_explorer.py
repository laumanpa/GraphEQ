#!/usr/bin/env -S python -m marimo edit --sandbox
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.23.3",
#     "numpy",
#     "plotly>=6.9.0",
#     "obspy",
#     "torch",
# ]
# ///
"""Interactive evaluation cockpit (AP K).

Bridges evaluate.py's clean i.i.d.-graph scoring and quickscan.py/detect.py's
real-data-with-no-ground-truth runs: pick a continuous synthetic test set
(scripts/generate_continuous_testset.py, AP I) or a curated dense real-data
span (scripts/select_dense_spans.py, AP J), pick a trained checkpoint, run the
*actual* deployed pipeline (inference.detect_events -- the same sliding-window
scan + stack + associate code real data uses) against it, and explore
detections against ground truth interactively.

Run with:
    marimo edit --sandbox notebooks/eval_explorer.py
"""

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full", app_title="GraphEQ — Evaluation Cockpit")


@app.cell
def _(mo):
    mo.md(r"""
    # GraphEQ — Evaluation Cockpit

    1. **Quelle wählen** — ein kontinuierlicher synthetischer Testdatensatz
       (AP I, mit Ground Truth) oder eine kuratierte dichte Realdaten-Zeitspanne
       (AP J, mit Katalog-Zeiten).
    2. **Stationen filtern** — optional den GNN-Input der Detektion auf einen
       Umkreis oder eine explizite Liste einschränken.
    3. **Modell & Parameter setzen, ausführen** — dieselbe `inference.detect_events`-
       Pipeline, die auch `scripts/detect.py` verwendet.
    4. **Explorieren** — Zeitachse, Kennzahlen, Drill-down pro Detektion.
    """)
    return


@app.cell
def _():
    import glob
    import json
    import os
    import sys
    from pathlib import Path
    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    return Path, glob, go, json, make_subplots, mo, os, sys


@app.cell
def _(mo, os):
    repo_path_ui = mo.ui.text(
        value=os.environ.get("GRAPHEQ_REPO", "."),
        label="GraphEQ-Repo (Pfad)", full_width=True,
    )
    device_ui = mo.ui.dropdown(
        options=["auto", "cuda", "cpu"], value="auto", label="Gerät",
    )
    testsets_dir_ui = mo.ui.text(
        value=os.environ.get("GRAPHEQ_TESTSETS", "./continuous_testsets"),
        label="Verzeichnis: synthetische Testsets (AP I)", full_width=True,
    )
    spans_dir_ui = mo.ui.text(
        value=os.environ.get("GRAPHEQ_SPANS", "./realdata_spans"),
        label="Verzeichnis: kuratierte Realdaten-Spans (AP J)", full_width=True,
    )
    mo.vstack([
        mo.md("## ⚙️ Konfiguration"),
        mo.hstack([repo_path_ui, device_ui], widths=[2, 1]),
        mo.hstack([testsets_dir_ui, spans_dir_ui], widths=[1, 1]),
    ])
    return device_ui, repo_path_ui, spans_dir_ui, testsets_dir_ui


@app.cell
def _(Path, device_ui, mo, repo_path_ui, sys):
    # --- Umgebung: torch + grapheq importieren (siehe grapheq_presentation.py) --
    env_msgs = []
    torch = None
    grapheq_ok = False
    device = "cpu"

    try:
        import torch  # noqa: F811
        _want = device_ui.value
        device = ("cuda" if (_want == "auto" and torch.cuda.is_available())
                  else ("cpu" if _want == "auto" else _want))
        env_msgs.append(f"✅ **torch {torch.__version__}** · Gerät: `{device}`")
    except ImportError:
        env_msgs.append("❌ **torch fehlt** → `pip install torch`.")

    _repo = Path(repo_path_ui.value).expanduser()
    _src = _repo / "src"
    if _src.exists() and str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

    CLASSES = ["NOISE", "VT", "LF", "DLF", "HYBRID"]
    load_model_for_inference = detect_events = None
    load_catalog = find_dense_spans = compare_to_catalogs = None
    read_inventory_meta = SDSClient = UTCDateTime = None
    if torch is not None:
        try:
            from grapheq.data.schema import CLASSES as _CLS
            from grapheq.inference import (
                load_model_for_inference as _lmfi, detect_events as _de,
                read_inventory_meta as _rim,
            )
            from grapheq.inference.catalog import (
                load_catalog as _lc, find_dense_spans as _fds,
                compare_to_catalogs as _ctc,
            )
            from obspy.clients.filesystem.sds import Client as _SDSClient
            from obspy import UTCDateTime as _UTC
            CLASSES = _CLS
            load_model_for_inference, detect_events = _lmfi, _de
            read_inventory_meta = _rim
            load_catalog, find_dense_spans, compare_to_catalogs = _lc, _fds, _ctc
            SDSClient, UTCDateTime = _SDSClient, _UTC
            grapheq_ok = True
            env_msgs.append(f"✅ **grapheq** importiert aus `{_repo}` · Klassen: {list(CLASSES)}")
        except Exception as _e:
            env_msgs.append(
                f"⚠️ **grapheq nicht importierbar** ({type(_e).__name__}: {_e}). "
                f"Prüfe den Repo-Pfad oben."
            )
    mo.md("### Umgebungs-Check\n\n" + "\n\n".join(env_msgs))
    return (
        SDSClient,
        compare_to_catalogs,
        detect_events,
        device,
        grapheq_ok,
        load_model_for_inference,
        read_inventory_meta,
    )


@app.cell
def _(Path, glob, json, mo, spans_dir_ui, testsets_dir_ui):
    # --- Quelle -- reaktiv (nicht im Formular): der Stationsfilter direkt
    # darunter muss das Inventar der gewählten Quelle sofort lesen können, um
    # seine Options-Liste zu befüllen, ohne erst auf einen Submit zu warten.
    def _scan(root, kind):
        found = {}
        if not root or not Path(root).exists():
            return found
        for mp in glob.glob(str(Path(root) / "**" / "meta.json"), recursive=True):
            try:
                with open(mp) as fh:
                    meta = json.load(fh)
            except Exception:
                continue
            base = Path(mp).parent
            cat_path = base / "catalog.jsonl"
            label = f"[{kind}] {base.name}"
            found[label] = {
                "kind": kind, "dir": str(base), "meta": meta,
                "catalog_path": str(cat_path) if cat_path.exists() else None,
            }
        return found

    source_options = {}
    source_options.update(_scan(testsets_dir_ui.value, "synthetic"))
    source_options.update(_scan(spans_dir_ui.value, "real"))
    if not source_options:
        source_options = {"(keine Quellen gefunden)": None}
    source_dropdown = mo.ui.dropdown(options=source_options, label="Quelle",
                                     value=next(iter(source_options)))
    mo.vstack([mo.md("## 1 · Quelle"), source_dropdown])
    return (source_dropdown,)


@app.cell
def _(Path, grapheq_ok, mo, os, read_inventory_meta, source_dropdown):
    # --- Stationsfilter für die Detektion selbst (nicht nur für die spätere
    # Anzeige) -- schränkt die Stationen ein, die tatsächlich in scan_and_stack
    # als GNN-Input verwendet werden. Reaktiv, damit die Options-Liste des
    # Multiselects sofort die Stationen der gewählten Quelle zeigt.
    mo.stop(not grapheq_ok, mo.md("⏸ Warte auf Umgebungs-Check (Repo-Pfad?)."))
    mo.stop(source_dropdown.value is None, mo.md("⏸ Keine Quelle ausgewählt."))

    _src_entry = source_dropdown.value
    _src_meta = _src_entry["meta"]
    _src_dir = Path(_src_entry["dir"])

    def _resolve(raw, is_dir, fallback_name):
        if raw and (os.path.isdir(raw) if is_dir else os.path.isfile(raw)):
            return raw
        return str(_src_dir / fallback_name)

    _inv_path = _resolve(_src_meta.get("inventory"), False, "inventory.xml")
    _inv, _avail_stations = read_inventory_meta(_inv_path)

    det_station_mode_ui = mo.ui.dropdown(
        options=["Alle Stationen", "Umkreis um Netzwerk-Zentroid", "Liste auswählen"],
        value="Alle Stationen", label="Stationsauswahl (Detektion)",
    )
    det_radius_km_ui = mo.ui.number(1.0, 5000.0, value=50.0, step=1.0, label="Radius (km)")
    _sta_options = sorted(_avail_stations.keys())
    det_station_list_ui = mo.ui.multiselect(
        options=_sta_options, value=_sta_options,
        label="Stationen (bei „Liste auswählen“)",
    )
    mo.vstack([
        mo.md(f"## 2 · Stationen für die Detektion filtern "
              f"({len(_sta_options)} verfügbar)"),
        mo.hstack([det_station_mode_ui, det_radius_km_ui], widths=[1, 1]),
        det_station_list_ui,
    ])
    return det_radius_km_ui, det_station_list_ui, det_station_mode_ui


@app.cell
def _(Path, glob, mo, repo_path_ui):
    # --- Modell + Detektionsparameter -- weiterhin als Formular: teure
    # detect_events-Läufe sollen nicht bei jedem Slider-Dreh neu starten (nur
    # explizites "Detektion ausführen" propagiert .value; siehe mo.ui.form).
    _repo = Path(repo_path_ui.value).expanduser()
    model_options = {}
    for _pt in sorted(glob.glob(str(_repo / "sweeps" / "*" / "*" / "model.pt"))):
        _rel = str(Path(_pt).relative_to(_repo)) if _repo in Path(_pt).parents else _pt
        model_options[_rel] = _pt
    for _pt in sorted(glob.glob(str(_repo / "*.pt"))):
        model_options[Path(_pt).name] = _pt
    if not model_options:
        model_options = {"(keine Checkpoints gefunden)": None}
    model_dropdown = mo.ui.dropdown(options=model_options, label="Checkpoint",
                                    value=next(iter(model_options)))

    threshold_ui = mo.ui.slider(0.0, 1.0, value=0.5, step=0.01, label="threshold")
    step_s_ui = mo.ui.number(1.0, 120.0, value=15.0, step=1.0, label="step_s")
    min_sep_ui = mo.ui.number(0.5, 60.0, value=2.0, step=0.5, label="min_sep_s")
    pick_height_ui = mo.ui.slider(0.0, 1.0, value=0.5, step=0.01, label="pick_height")
    blo_ui = mo.ui.slider(0.0, 0.5, value=0.10, step=0.01, label="b_lo_frac")
    bhi_ui = mo.ui.slider(0.5, 1.0, value=0.80, step=0.01, label="b_hi_frac")
    knn_ui = mo.ui.number(2, 30, value=10, step=1, label="knn_k")
    classify_physics_ui = mo.ui.checkbox(value=False, label="classify_physics (MDN/source_physics)")

    run_form = mo.ui.dictionary({
        "model": model_dropdown,
        "threshold": threshold_ui,
        "step_s": step_s_ui,
        "min_sep_s": min_sep_ui,
        "pick_height": pick_height_ui,
        "b_lo_frac": blo_ui,
        "b_hi_frac": bhi_ui,
        "knn_k": knn_ui,
        "classify_physics": classify_physics_ui,
    }).form(
        label="## 3 · Modell & Detektionsparameter",
        submit_button_label="▶ Detektion ausführen",
        bordered=True,
    )
    run_form
    return (run_form,)


@app.cell
def _(Path, SDSClient, go, grapheq_ok, mo, os, read_inventory_meta, source_dropdown):
    # --- Plotten der ausgewählten section (Rohdaten-Inspektion vor der Detektion)
    # Läuft unabhängig von der (teuren) Detektion weiter unten -- so lassen
    # sich Rauschkontinuität, Lücken, Clipping etc. der gewählten Quelle sofort
    # prüfen, ohne erst detect_events abzuwarten. Reagiert direkt auf
    # source_dropdown (nicht mehr über run_form), braucht also keinen Submit.
    mo.stop(not grapheq_ok, mo.md("⏸ Warte auf Umgebungs-Check (Repo-Pfad?)."))
    mo.stop(source_dropdown.value is None, mo.md("⏸ Keine Quelle ausgewählt."))

    _src_entry = source_dropdown.value
    _src_meta = _src_entry["meta"]
    _src_dir = Path(_src_entry["dir"])

    # sds_root/inventory in meta.json sind relativ zum Verzeichnis der
    # Generierung gespeichert -- fällt bei anderem cwd auf das feste
    # sds/inventory.xml-Layout neben meta.json zurück (siehe Zelle unten).
    def _resolve(raw, is_dir, fallback_name):
        if raw and (os.path.isdir(raw) if is_dir else os.path.isfile(raw)):
            return raw
        return str(_src_dir / fallback_name)

    _sds_root = _resolve(_src_meta.get("sds_root"), True, "sds")
    _inv_path = _resolve(_src_meta.get("inventory"), False, "inventory.xml")
    _scan_start = float(_src_meta["start"])
    _scan_end = float(_src_meta.get("end", _scan_start + _src_meta.get("duration_s", 3600.0)))

    _client = SDSClient(_sds_root)
    _inv, _stations = read_inventory_meta(_inv_path)

    from obspy import UTCDateTime as _UTC4
    import numpy as _np

    def _decimate_minmax(t, y, max_points=3000):
        # A multi-hour span at 40 Hz is millions of samples/station -- sent
        # to the browser verbatim across ~20 stations that's the "output
        # too large" marimo hit. Bin into ~max_points//2 bins and keep each
        # bin's (min, max) in time order: unlike plain strided decimation,
        # this can't hide the very artefacts this plot exists to catch
        # (zero-gaps, seam transients, clipping) inside a skipped stride.
        n = len(y)
        if n <= max_points:
            return t, y
        n_bins = max(max_points // 2, 1)
        bin_size = n // n_bins
        n_trim = n_bins * bin_size
        y_bins = y[:n_trim].reshape(n_bins, bin_size)
        t_bins = t[:n_trim].reshape(n_bins, bin_size)
        rows = _np.arange(n_bins)
        idx_min = y_bins.argmin(axis=1)
        idx_max = y_bins.argmax(axis=1)
        first_is_min = idx_min <= idx_max
        idx_first = _np.where(first_is_min, idx_min, idx_max)
        idx_second = _np.where(first_is_min, idx_max, idx_min)
        out_t = _np.empty(n_bins * 2)
        out_y = _np.empty(n_bins * 2)
        out_t[0::2] = t_bins[rows, idx_first]
        out_y[0::2] = y_bins[rows, idx_first]
        out_t[1::2] = t_bins[rows, idx_second]
        out_y[1::2] = y_bins[rows, idx_second]
        return out_t, out_y

    _fig = go.Figure()
    _yticks, _ylabels = [], []
    for _i, (_key, _m) in enumerate(sorted(_stations.items())):
        try:
            _st = _client.get_waveforms(
                _m["net"], _m["sta"], _m["loc"], _m["band"] + "Z",
                _UTC4(_scan_start), _UTC4(_scan_end))
            _st.merge(-1)
        except Exception:
            continue
        if not _st:
            continue
        _tr = _st[0]
        _t_rel = _tr.times() + (float(_tr.stats.starttime) - _scan_start)
        _scale = _tr.data.std()
        _norm = _tr.data / _scale if _scale > 0 else _tr.data
        _t_rel, _norm = _decimate_minmax(_t_rel, _norm)
        _offset = _i * 6.0
        # Plain (SVG) Scatter, not Scattergl: after min/max decimation each
        # trace is only ~3000 points, so WebGL buys nothing here and only
        # costs portability -- some embedded/remote browser contexts (e.g.
        # VS Code's built-in Simple Browser) have no WebGL context at all.
        _fig.add_trace(go.Scatter(
            x=_t_rel, y=_norm + _offset, mode="lines",
            line=dict(width=1), name=_key, showlegend=False,
        ))
        _yticks.append(_offset)
        _ylabels.append(_key)

    mo.stop(not _yticks,
           mo.md(f"⚠️ Keine Wellenformen gefunden in `{_sds_root}` "
                 f"für [{_scan_start:.0f}, {_scan_end:.0f}]."))

    _fig.update_layout(
        title=f"Rohdaten-Section — {_src_dir.name}  "
              f"[{_scan_start:.0f}, {_scan_end:.0f}]  "
              f"({(_scan_end - _scan_start) / 60:.1f} min)",
        xaxis_title="Zeit relativ zum Start (s)",
        yaxis=dict(tickmode="array", tickvals=_yticks, ticktext=_ylabels,
                   title="Station (Z, normiert + versetzt)"),
        height=max(90 * len(_yticks), 300),
        margin=dict(t=50, b=40),
    )
    mo.ui.plotly(_fig)
    return


@app.cell
def _(
    Path,
    SDSClient,
    det_radius_km_ui,
    det_station_list_ui,
    det_station_mode_ui,
    detect_events,
    device,
    grapheq_ok,
    json,
    load_model_for_inference,
    mo,
    os,
    read_inventory_meta,
    run_form,
    source_dropdown,
):
    # --- Ausgewählte Quelle/Modell/Parameter validieren + Detektion ausführen -
    mo.stop(not grapheq_ok, mo.md("⏸ Warte auf Umgebungs-Check (Repo-Pfad?)."))
    mo.stop(source_dropdown.value is None, mo.md("⏸ Keine Quelle ausgewählt."))
    mo.stop(run_form.value is None,
           mo.md("⏸ Modell/Parameter wählen, dann **Detektion ausführen** klicken."))

    form_vals = run_form.value
    src_entry = source_dropdown.value
    mo.stop(form_vals["model"] is None, mo.md("⏸ Kein Checkpoint ausgewählt."))

    src_meta = src_entry["meta"]
    src_dir = Path(src_entry["dir"])

    # sds_root/inventory in meta.json are stored relative to wherever the
    # generation script was RUN FROM (generate_continuous_testset.py /
    # select_dense_spans.py don't know where this notebook's cwd will be) --
    # if that path doesn't resolve as-is, fall back to the fixed "sds" /
    # "inventory.xml" layout every generator writes right next to meta.json
    # itself, which is cwd-independent and survives moving the folder.
    def _resolve(raw, is_dir, fallback_name):
        if raw and (os.path.isdir(raw) if is_dir else os.path.isfile(raw)):
            return raw
        return str(src_dir / fallback_name)

    sds_root = _resolve(src_meta.get("sds_root"), True, "sds")
    inv_path = _resolve(src_meta.get("inventory"), False, "inventory.xml")
    target_sps = src_meta["target_sps"]
    bandpass = tuple(src_meta["bandpass"])
    scan_start = float(src_meta["start"])
    scan_end = float(src_meta.get("end", scan_start + src_meta.get("duration_s", 3600.0)))
    catalog_path = src_entry.get("catalog_path")

    model, T, model_classes, edge_features, node_normalizer = load_model_for_inference(
        form_vals["model"], device)

    client = SDSClient(sds_root)
    inv, stations_all = read_inventory_meta(inv_path)

    # Stationsfilter aus ## 2 -- schränkt den tatsächlichen GNN-Input der
    # Detektion ein (nicht nur eine spätere Anzeige): viele schwache/weit
    # entfernte Stationen verwässern sonst den ungewichteten mean-Pool im
    # Graph-Readout (siehe gnn.py: g_mean = scatter_mean(...) über alle
    # Knoten gleich gewichtet).
    _all_keys = sorted(stations_all.keys())
    if det_station_mode_ui.value == "Liste auswählen":
        _det_keys = [s for s in det_station_list_ui.value if s in stations_all]
    elif det_station_mode_ui.value == "Umkreis um Netzwerk-Zentroid":
        import numpy as _np4
        from obspy.geodetics import gps2dist_azimuth as _gps2dist2
        _cen_lat = _np4.mean([stations_all[s]["lat"] for s in _all_keys])
        _cen_lon = _np4.mean([stations_all[s]["lon"] for s in _all_keys])
        _det_keys = [
            s for s in _all_keys
            if _gps2dist2(_cen_lat, _cen_lon,
                         stations_all[s]["lat"], stations_all[s]["lon"])[0] / 1000.0
               <= det_radius_km_ui.value
        ]
    else:
        _det_keys = _all_keys
    mo.stop(not _det_keys,
           mo.md("⚠️ Keine Stationen erfüllen die Detektions-Stationsauswahl (## 2)."))
    stations = {k: stations_all[k] for k in _det_keys}

    # return_raw_p_event=True: also keep the graph-level p_event of every
    # scanned window, gated or not -- scan_and_stack otherwise discards
    # anything below `threshold` without a trace, which is exactly why a
    # missed event's stacked "p" trace (## 5/6 below) can't tell you whether
    # the model scored it near-zero (a real miss) or just under threshold.
    used_threshold = form_vals["threshold"]
    events, stacked, raw_p_event = detect_events(
        client, inv, stations, model, T, target_sps, bandpass,
        scan_start, scan_end, form_vals["step_s"], used_threshold, 32, device,
        edge_features=edge_features, node_normalizer=node_normalizer,
        knn_k=int(form_vals["knn_k"]), remove_response=False, zerophase=False,
        b_lo_frac=form_vals["b_lo_frac"], b_hi_frac=form_vals["b_hi_frac"],
        min_sep_s=form_vals["min_sep_s"], pick_height=form_vals["pick_height"],
        classify_physics=form_vals["classify_physics"],
        return_raw_p_event=True,
    )

    gt_times = []
    if catalog_path:
        with open(catalog_path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    gt_times.append(json.loads(line)["time"])

    mo.md(f"✅ **{len(events)} Detektionen** über "
          f"[{scan_start:.0f}, {scan_end:.0f}] ({(scan_end-scan_start)/3600:.1f}h)  ·  "
          f"{len(stations)}/{len(stations_all)} Stationen verwendet  ·  "
          f"{len(gt_times)} Ground-Truth-/Katalog-Ereignisse in diesem Zeitraum.")
    return client, events, gt_times, raw_p_event, stacked, stations, used_threshold


@app.cell
def _(compare_to_catalogs, events, gt_times, mo):
    mo.stop(not events, mo.md("Keine Detektionen — nichts zu vergleichen."))
    _report = compare_to_catalogs(events, [("ground_truth", gt_times)], tol=10.0)
    _cat = _report["catalogs"]["ground_truth"]
    mo.md(
        f"### Kennzahlen (Toleranz ±10s)\n\n"
        f"- Recall: **{_cat['recall']:.1%}** ({_cat['recalled']}/{_cat['n_events']})\n"
        f"- Neue Kandidaten (kein Katalog-Match): **{_report['n_new_candidates']}**"
    )
    return


@app.cell
def _(events, go, gt_times, mo):
    mo.stop(not events and not gt_times, mo.md(""))
    _fig = go.Figure()
    if events:
        _fig.add_trace(go.Scatter(
            x=[e["time"] for e in events],
            y=[e.get("n_stations", 1) for e in events],
            mode="markers", name="Detektionen",
            marker=dict(size=10, color="#2196F3"),
            text=[f"n_sta={e.get('n_stations')}" for e in events],
        ))
    if gt_times:
        _fig.add_trace(go.Scatter(
            x=gt_times, y=[0] * len(gt_times),
            mode="markers", name="Ground Truth / Katalog",
            marker=dict(size=8, symbol="line-ns-open", color="#888"),
        ))
    _fig.update_layout(
        title="Zeitachse: Detektionen vs. Ground Truth",
        xaxis_title="Zeit (POSIX s)", yaxis_title="n_stations",
        height=350, margin=dict(t=40, b=40),
    )
    mo.ui.plotly(_fig)
    return


@app.cell
def _(events, mo):
    mo.stop(not events, mo.md(""))
    detail_options = {
        f"#{i}  t={e['time']:.0f}  n_sta={e.get('n_stations')}": i
        for i, e in enumerate(events)
    }
    detail_picker = mo.ui.dropdown(options=detail_options, label="Detektion",
                                   value=next(iter(detail_options)))
    mo.vstack([mo.md("## 4 · Drill-down"), detail_picker])
    return (detail_picker,)


@app.cell
def _(client, detail_picker, events, go, make_subplots, mo, stations):
    mo.stop(detail_picker.value is None, mo.md(""))
    _ev = events[detail_picker.value]
    _picks = _ev.get("picks", {})
    mo.stop(not _picks, mo.md("Keine Picks für diese Detektion."))

    from obspy import UTCDateTime as _UTC2
    pad_s = 20.0
    _t0 = _ev["time"] - pad_s
    _t1 = _ev["time"] + pad_s + 30.0

    _fig = make_subplots(rows=len(_picks), cols=1, shared_xaxes=True,
                         subplot_titles=list(_picks.keys()))
    for _i, (_sta, _pk) in enumerate(_picks.items(), start=1):
        if _sta not in stations:
            continue
        try:
            st = client.get_waveforms(
                "*", stations[_sta].get("sta", _sta), "*", "*Z",
                _UTC2(_t0), _UTC2(_t1))
        except Exception:
            continue
        if not st:
            continue
        tr = st[0]
        t_rel = tr.times() + (float(tr.stats.starttime) - _ev["time"])
        _fig.add_trace(go.Scatter(x=t_rel, y=tr.data, mode="lines",
                                  line=dict(width=1), showlegend=False),
                       row=_i, col=1)
        if _pk and _pk.get("t") is not None:
            _fig.add_vline(x=_pk["t"] - _ev["time"], line_dash="dash",
                           line_color="black", row=_i, col=1)
    _fig.update_layout(height=120 * max(len(_picks), 1),
                       title=f"Detektion #{detail_picker.value} — {_ev.get('class', '')}",
                       margin=dict(t=60, b=30))
    mo.ui.plotly(_fig)
    return


@app.cell
def _(gt_times, mo):
    # --- Katalog-Event auswählen (Ground Truth, nicht Modell-Detektion) -------
    mo.stop(not gt_times, mo.md("⏸ Keine Katalog-/Ground-Truth-Ereignisse für diese Quelle."))
    from obspy import UTCDateTime as _UTC5
    catalog_options = {
        f"#{i}  {_UTC5(t)}  (t={t:.0f})": t
        for i, t in enumerate(sorted(gt_times))
    }
    catalog_picker = mo.ui.dropdown(options=catalog_options, label="Katalog-Ereignis",
                                    value=next(iter(catalog_options)))
    mo.vstack([mo.md("## 5 · Katalog-Event vs. GNN-Wahrscheinlichkeit"), catalog_picker])
    return (catalog_picker,)


@app.cell
def _(mo, stations):
    # --- Filter- + Stationsauswahl für die Section unten ----------------------
    # Reaktiv (kein Formular/Submit) -- Refetch + Filtern einer Handvoll
    # Stationen über ein 120s-Fenster ist schnell genug, um bei jeder Änderung
    # sofort neu zu zeichnen, anders als die (teure) Detektion oben.
    filter_lo_ui = mo.ui.number(0.01, 50.0, value=1.0, step=0.1,
                               label="Bandpass lo (Hz)")
    filter_hi_ui = mo.ui.number(0.1, 50.0, value=10.0, step=0.5,
                                label="Bandpass hi (Hz)")
    station_mode_ui = mo.ui.dropdown(
        options=["Alle Stationen", "Umkreis um Netzwerk-Zentroid", "Liste auswählen"],
        value="Alle Stationen", label="Stationsauswahl",
    )
    radius_km_ui = mo.ui.number(1.0, 5000.0, value=50.0, step=1.0, label="Radius (km)")
    _sta_options = sorted(stations.keys())
    station_list_ui = mo.ui.multiselect(
        options=_sta_options, value=_sta_options, label="Stationen (bei „Liste auswählen“)",
    )
    mo.vstack([
        mo.hstack([filter_lo_ui, filter_hi_ui], widths=[1, 1]),
        mo.hstack([station_mode_ui, radius_km_ui], widths=[1, 1]),
        station_list_ui,
    ])
    return filter_hi_ui, filter_lo_ui, radius_km_ui, station_list_ui, station_mode_ui


@app.cell
def _(
    catalog_picker,
    client,
    filter_hi_ui,
    filter_lo_ui,
    go,
    make_subplots,
    mo,
    radius_km_ui,
    raw_p_event,
    stacked,
    station_list_ui,
    station_mode_ui,
    stations,
    used_threshold,
):
    # --- Section um ein Katalog-Event parallel zur gestackten GNN-Wahrschein-
    # lichkeit (pick_sequence-Trace aus `stacked`) -- zeigt direkt, ob/wo das
    # Modell in der Nähe eines bekannten (Katalog-)Ereignisses überhaupt
    # reagiert, unabhängig davon, ob daraus eine assoziierte Detektion wurde.
    mo.stop(catalog_picker.value is None, mo.md(""))
    mo.stop(not stacked, mo.md("⏸ Kein gestackter Wahrscheinlichkeits-Trace vorhanden "
                              "(Detektion oben zuerst ausführen)."))

    import numpy as _np2
    from obspy import UTCDateTime as _UTC6

    _t_ev = catalog_picker.value
    _pad_s = 60.0
    _t0 = _t_ev - _pad_s
    _t1 = _t_ev + _pad_s

    # Stationsauswahl: alle / Umkreis um den Netzwerk-Zentroid / explizite
    # Liste. Weder AP I's noch AP J's catalog.jsonl speichert eine
    # Ereignis-Position (nur Zeit + Picks bzw. nur Zeit) -- der Netzwerk-
    # Zentroid ist der einzige immer verfügbare Bezugspunkt für "Umkreis".
    _all_keys = sorted(stations.keys())
    if station_mode_ui.value == "Liste auswählen":
        _sta_keys = [s for s in station_list_ui.value if s in stations]
    elif station_mode_ui.value == "Umkreis um Netzwerk-Zentroid":
        from obspy.geodetics import gps2dist_azimuth as _gps2dist
        _cen_lat = _np2.mean([stations[s]["lat"] for s in _all_keys])
        _cen_lon = _np2.mean([stations[s]["lon"] for s in _all_keys])
        _sta_keys = [
            s for s in _all_keys
            if _gps2dist(_cen_lat, _cen_lon,
                        stations[s]["lat"], stations[s]["lon"])[0] / 1000.0
               <= radius_km_ui.value
        ]
    else:
        _sta_keys = _all_keys
    mo.stop(not _sta_keys,
           mo.md("⚠️ Keine Stationen erfüllen die Auswahl (Radius/Liste prüfen)."))

    # Alle Stationen teilen dasselbe Zeitraster (ein gemeinsames t0/t1/dt_bin
    # für den ganzen Scan) -- eine Maske reicht für alle.
    _any_t = next(iter(stacked.values()))["t"]
    _mask = (_any_t >= _t0) & (_any_t < _t1)
    mo.stop(not _np2.any(_mask),
           mo.md(f"⚠️ [{_t0:.0f}, {_t1:.0f}] liegt außerhalb des gescannten Bereichs."))
    _t_rel_p = _any_t[_mask] - _t_ev

    _n_rows = len(_sta_keys) + 1
    _fig = make_subplots(
        rows=_n_rows, cols=1, shared_xaxes=True, vertical_spacing=0.02,
        row_heights=[1.4] + [1.0] * len(_sta_keys),
        subplot_titles=["GNN-Wahrscheinlichkeit (pick_sequence, gestackt)"] + _sta_keys,
    )

    _p_rows = []
    for _sta in _sta_keys:
        _tr_stack = stacked.get(_sta)
        if _tr_stack is None:
            continue
        _p_rel = _tr_stack["p"][_mask]
        _p_rows.append(_p_rel)
        _fig.add_trace(go.Scatter(
            x=_t_rel_p, y=_p_rel, mode="lines",
            line=dict(width=1, color="#90a4ae"), name=_sta, showlegend=False,
        ), row=1, col=1)
    if _p_rows:
        _p_mean = _np2.nanmean(_np2.vstack(_p_rows), axis=0)
        _fig.add_trace(go.Scatter(
            x=_t_rel_p, y=_p_mean, mode="lines",
            line=dict(width=2, color="#1565C0"), name="Mittel", showlegend=False,
        ), row=1, col=1)

    # Roher (ungegateter) fensterweiser p_event -- ein Fenster, das die
    # threshold-Schwelle nicht erreicht, hinterlässt sonst NIRGENDS eine
    # Spur (weder in `stacked` noch in den Events), sodass eine fehlende
    # gestackte Kurve nicht zwischen "Modell hat nahe Null bewertet" und
    # "lag knapp unter der Schwelle" unterscheiden lässt. Das hier schon.
    if raw_p_event:
        _raw_t_all = _np2.array([w for w, _ in raw_p_event])
        _raw_p_all = _np2.array([p for _, p in raw_p_event])
        _raw_mask = (_raw_t_all >= _t0) & (_raw_t_all < _t1)
        if _np2.any(_raw_mask):
            _fig.add_trace(go.Scatter(
                x=_raw_t_all[_raw_mask] - _t_ev, y=_raw_p_all[_raw_mask],
                mode="lines", line=dict(width=1.5, color="#EF6C00", dash="dot"),
                name="p_event (roh, ungegated)", showlegend=True,
            ), row=1, col=1)
    _fig.add_hline(y=used_threshold, line_dash="dash", line_color="#EF6C00",
                   opacity=0.5, row=1, col=1)
    _fig.add_vline(x=0, line_dash="dash", line_color="black", row=1, col=1)
    _fig.update_yaxes(range=[0, 1], row=1, col=1)

    _n_wave = 0
    for _i, _sta in enumerate(_sta_keys, start=2):
        _m = stations[_sta]
        try:
            _st = client.get_waveforms(
                _m["net"], _m["sta"], _m["loc"], _m["band"] + "Z",
                _UTC6(_t0), _UTC6(_t1))
            _st.merge(-1)
            _st.detrend("demean")
            _st.filter("bandpass", freqmin=filter_lo_ui.value,
                      freqmax=filter_hi_ui.value, corners=4, zerophase=False)
        except Exception:
            continue
        if not _st:
            continue
        _tr = _st[0]
        _t_wave = _tr.times() + (float(_tr.stats.starttime) - _t_ev)
        _fig.add_trace(go.Scatter(
            x=_t_wave, y=_tr.data, mode="lines",
            line=dict(width=1), name=_sta, showlegend=False,
        ), row=_i, col=1)
        _fig.add_vline(x=0, line_dash="dash", line_color="black", row=_i, col=1)
        _n_wave += 1

    mo.stop(_n_wave == 0,
           mo.md(f"⚠️ Keine Wellenformen um t={_t_ev:.0f} gefunden."))

    _fig.update_layout(
        height=140 * _n_rows,
        title=f"Katalog-Event {_UTC6(_t_ev)}  ·  ±{_pad_s:.0f}s  ·  "
              f"Bandpass {filter_lo_ui.value:.2f}–{filter_hi_ui.value:.2f} Hz  ·  "
              f"{len(_sta_keys)} Station(en)",
        margin=dict(t=60, b=30),
    )
    _fig.update_xaxes(title_text="Zeit relativ zum Katalog-Event (s)", row=_n_rows, col=1)
    mo.ui.plotly(_fig)
    return


if __name__ == "__main__":
    app.run()
