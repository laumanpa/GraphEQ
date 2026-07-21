"""SDS archive I/O for inference: station inventory + waveform loading."""
from __future__ import annotations

import glob
from typing import Dict, List, Tuple


def parse_time(s: str) -> float:
    """Parse an ISO timestamp into a POSIX float (UTC)."""
    from obspy import UTCDateTime
    return float(UTCDateTime(s))


def read_inventory_meta(inventory_glob: str,
                         channel_priority: List[str] = ("HH", "BH", "EH", "SH"),
                         at_time=None,
                         ) -> Tuple[object, Dict[str, dict]]:
    """Load StationXML files and pick one 3-component channel set per station.

    Parameters
    ----------
    inventory_glob
        Filesystem glob pointing at one or more StationXML files.
    channel_priority
        Band codes (the first two characters of an ObsPy channel code) tried
        in order; the first that has Z + (N,E) or Z + (1,2) is selected.
    at_time
        Optional timestamp (anything ``obspy.UTCDateTime`` accepts, e.g. an
        ISO string or POSIX float). When given, only channel epochs active
        at this time are considered -- stations whose band changed over
        their deployment history (e.g. EH -> HH after an instrument swap)
        would otherwise have a later epoch's band picked even though it
        has no data at the requested time. If no epoch covers `at_time`
        exactly (a metadata gap), the single closest epoch is used instead
        of dropping the station.

    Returns
    -------
    ``(inventory, stations)`` where ``stations`` is a dict
    ``{"NET.STA": {net, sta, loc, band, lat, lon}}``.
    """
    import os
    from obspy import read_inventory, UTCDateTime
    if os.path.isdir(inventory_glob):
        inventory_glob = os.path.join(inventory_glob.rstrip("/"), "*.xml")
    paths = sorted(glob.glob(inventory_glob))
    if not paths:
        raise SystemExit(f"No StationXML found at {inventory_glob}")
    inv = read_inventory(paths[0])
    for p in paths[1:]:
        inv += read_inventory(p)

    at = UTCDateTime(at_time) if at_time is not None else None

    # StationXML commonly splits one physical station across multiple
    # ``Station`` elements sharing the same code -- one per deployment
    # epoch (recorder swap, sensor change, etc.), each holding only *its
    # own* channels. Merge them back into one channel list per (net, sta)
    # before epoch selection, otherwise whichever epoch object happens to
    # be last in the file silently wins regardless of `at_time`.
    sta_channels: Dict[str, list] = {}
    sta_repr: Dict[str, object] = {}
    net_of: Dict[str, str] = {}
    for net in inv:
        for sta in net:
            key = f"{net.code}.{sta.code}"
            sta_channels.setdefault(key, []).extend(sta.channels)
            sta_repr[key] = sta
            net_of[key] = net.code

    stations: Dict[str, dict] = {}
    for key, channels in sta_channels.items():
        sta = sta_repr[key]

        if at is not None:
            active = [ch for ch in channels
                      if (ch.start_date is None or ch.start_date <= at)
                      and (ch.end_date is None or ch.end_date >= at)]
            if active:
                channels = active
            else:
                # No epoch covers `at` exactly -- metadata gaps/stale end
                # dates are common when a deployment's StationXML wasn't
                # kept in sync with an archive that kept recording. Fall
                # back to the single closest epoch (by end/start_date)
                # rather than either dropping the station or mixing
                # channels from unrelated epochs (which is what caused the
                # wrong-band bug this parameter fixes in the first place).
                def _gap(ch):
                    gaps = []
                    if ch.end_date is not None and ch.end_date < at:
                        gaps.append(at - ch.end_date)
                    if ch.start_date is not None and ch.start_date > at:
                        gaps.append(ch.start_date - at)
                    return min(gaps) if gaps else 0
                nearest = min(channels, key=_gap, default=None)
                if nearest is None:
                    continue
                channels = [ch for ch in channels
                            if ch.start_date == nearest.start_date
                            and ch.end_date == nearest.end_date]

        # Group channels by (location_code, band)
        groups: Dict[Tuple[str, str], set] = {}
        for ch in channels:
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
            "net": net_of[key], "sta": sta.code,
            "lat": float(sta.latitude), "lon": float(sta.longitude),
            "loc": chosen[0], "band": chosen[1],
        }
    if not stations:
        raise SystemExit("No 3-component stations found in inventory.")
    print(f"[inv] {len(stations)} stations with 3-C selected.")
    return inv, stations


def _get_waveforms_relabeled(client, network: str, station: str,
                              channel: str, starttime, endtime):
    """Fetch from an SDS archive, tolerating a stale network/location code
    in the MiniSEED headers or filenames.

    Some archives get re-keyed under a new FDSN network code (directory
    layout renamed) without the trace headers inside the files being
    rewritten -- ObsPy's SDS client finds the file by path but then
    silently drops every trace because ``get_waveforms`` filters results
    by the *header* network, which still holds the old code. The location
    code can drift the same way (inventory says "", archive files use
    "00"). Here we locate the file by (network, station, channel) only --
    wildcarding location so a stale location code in the inventory doesn't
    also block the match -- read it without the header filter, then stamp
    the requested network code onto whatever traces come back. This never
    touches the archive on disk -- only the in-memory Stream is relabeled.
    """
    from obspy import read, Stream
    from obspy.clients.filesystem.sds import ObsPyMSEEDFilesizeTooSmallError

    full_paths = client._get_filenames(
        network=network, station=station, location="*",
        channel=channel, starttime=starttime, endtime=endtime,
        sds_type=client.sds_type)
    st = Stream()
    for full_path in full_paths:
        try:
            st += read(full_path, format=client.format,
                      starttime=starttime, endtime=endtime)
        except ObsPyMSEEDFilesizeTooSmallError:
            continue
    for tr in st:
        tr.stats.network = network
    st.trim(starttime, endtime)
    st.merge(-1)
    return st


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
            # The archive file may exist under this network's directory
            # tree but carry a stale network code in its MiniSEED header
            # (e.g. an SDS root re-keyed to a new FDSN code without
            # rewriting the files) -- retry tolerating that mismatch.
            try:
                st = _get_waveforms_relabeled(client, m["net"], m["sta"],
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
