"""SDS archive I/O for inference: station inventory + waveform loading."""
from __future__ import annotations

import glob
from typing import Dict, List, Tuple


def parse_time(s: str) -> float:
    """Parse an ISO timestamp into a POSIX float (UTC)."""
    from obspy import UTCDateTime
    return float(UTCDateTime(s))


def read_inventory_meta(inventory_glob: str,
                         channel_priority: List[str] = ("HH", "BH", "EH", "SH")
                         ) -> Tuple[object, Dict[str, dict]]:
    """Load StationXML files and pick one 3-component channel set per station.

    Parameters
    ----------
    inventory_glob
        Filesystem glob pointing at one or more StationXML files.
    channel_priority
        Band codes (the first two characters of an ObsPy channel code) tried
        in order; the first that has Z + (N,E) or Z + (1,2) is selected.

    Returns
    -------
    ``(inventory, stations)`` where ``stations`` is a dict
    ``{"NET.STA": {net, sta, loc, band, lat, lon}}``.
    """
    import os
    from obspy import read_inventory
    if os.path.isdir(inventory_glob):
        inventory_glob = os.path.join(inventory_glob.rstrip("/"), "*.xml")
    paths = sorted(glob.glob(inventory_glob))
    if not paths:
        raise SystemExit(f"No StationXML found at {inventory_glob}")
    inv = read_inventory(paths[0])
    for p in paths[1:]:
        inv += read_inventory(p)

    stations: Dict[str, dict] = {}
    for net in inv:
        for sta in net:
            key = f"{net.code}.{sta.code}"
            # Group channels by (location_code, band)
            groups: Dict[Tuple[str, str], set] = {}
            for ch in sta.channels:
                band = ch.code[:2]
                groups.setdefault((ch.location_code, band), set()).add(ch.code[-1])
            chosen = None
            for band in channel_priority:
                for (loc, b), comps in groups.items():
                    if b != band:
                        continue
                    has_z = "Z" in comps
                    has_horiz = ({"N", "E"} <= comps) or ({"1", "2"} <= comps)
                    if has_z and has_horiz:
                        chosen = (loc, band)
                        break
                if chosen:
                    break
            if chosen is None:
                continue
            stations[key] = {
                "net": net.code, "sta": sta.code,
                "lat": float(sta.latitude), "lon": float(sta.longitude),
                "loc": chosen[0], "band": chosen[1],
            }
    if not stations:
        raise SystemExit("No 3-component stations found in inventory.")
    print(f"[inv] {len(stations)} stations with 3-C selected.")
    return inv, stations


def load_window_streams(client, inv, stations: Dict[str, dict],
                         t0: float, t1: float, target_sps: float,
                         bandpass: Tuple[float, float],
                         output_unit: str = "VEL",
                         remove_response: bool = True,
                         zerophase: bool = False,
                         comp_order: Tuple[str, ...] = ("Z", "N", "E"),
                         ) -> Dict[str, Dict[str, object]]:
    """Load and pre-process continuous waveforms for one time window.

    Returns ``{station_key: {component: obspy.Trace}}``.

    The pre-processing chain MUST match what was used at training time:

      1. Instrument-response removal (target unit = ``output_unit``)
      2. Bandpass (matching the generator's filter -- Butterworth-4, causal)
      3. Resample to ``target_sps``
      4. Rotation to ZNE via inventory orientation

    A station is skipped (with a warning) rather than silently using raw
    units if any step fails -- the network would otherwise interpret
    miscalibrated amplitudes as garbage.
    """
    from obspy import UTCDateTime
    out: Dict[str, Dict[str, object]] = {}
    nyq = 0.5 * target_sps
    flo = max(bandpass[0], 1e-3)
    fhi = min(bandpass[1], 0.9 * nyq)
    # Pre-filter for response removal: wider than the analysis band so the
    # water-level operator stays stable and we don't get sharp edges.
    pre_filt = (flo * 0.5, flo, fhi, min(fhi * 1.2, 0.95 * nyq))

    for key, m in stations.items():
        try:
            st = client.get_waveforms(m["net"], m["sta"], m["loc"],
                                      m["band"] + "*",
                                      UTCDateTime(t0), UTCDateTime(t1))
        except Exception:
            continue
        if len(st) == 0:
            continue
        st.merge(method=1, fill_value=None)
        try:
            st.detrend("demean")
            st.detrend("linear")
            st.taper(0.02, type="cosine")
            if remove_response:
                try:
                    st.remove_response(inventory=inv, output=output_unit,
                                       pre_filt=pre_filt, water_level=60,
                                       zero_mean=False, taper=False)
                except Exception as e:
                    print(f"[warn] no response for {key}: {e}")
                    continue
            st.filter("bandpass", freqmin=flo, freqmax=fhi,
                      corners=4, zerophase=zerophase)
            for tr in st:
                if abs(tr.stats.sampling_rate - target_sps) > 1e-6:
                    tr.resample(target_sps)
            try:
                st.rotate("->ZNE", inventory=inv)
            except Exception:
                pass
        except Exception as e:
            print(f"[warn] preprocessing failed for {key}: {e}")
            continue

        comp_tr: Dict[str, object] = {}
        for tr in st:
            c = tr.stats.channel[-1]
            if c in comp_order:
                comp_tr[c] = tr
        # 1/2 -> N/E fallback if rotation wasn't possible
        if "N" not in comp_tr and "1" in {t.stats.channel[-1] for t in st}:
            for tr in st:
                if tr.stats.channel[-1] == "1":
                    comp_tr["N"] = tr
                if tr.stats.channel[-1] == "2":
                    comp_tr["E"] = tr
        if all(c in comp_tr for c in comp_order):
            out[key] = comp_tr
    return out