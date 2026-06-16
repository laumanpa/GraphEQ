# Event Data Schema

Every event consists of exactly two files.

## `event_<id>.npz`

| Field           | Type              | Description                                   |
|-----------------|-------------------|-----------------------------------------------|
| `data`          | float32 (C, N)    | Waveform data, C channels × N samples         |
| `channel_codes` | str array (C,)    | Channel codes in `<net>.<sta>..<cha>` format   |
| `dt`            | float32 scalar    | Sampling interval in seconds                   |
| `event_class`   | str               | One of `{NOISE, VT, LF, DLF, HYBRID}`         |

## `catalog.jsonl` (one JSON object per line)

```json
{
  "event_id": "000042",
  "event_class": "DLF",
  "is_kinematic_resonance": true,
  "depth_m": 25000.0,
  "magnitude": 0.8,
  "scalar_moment_Nm": 5.6e11,
  "strike": 120.0,
  "dip": 55.0,
  "rake": -85.0,
  "clvd_frac": 0.15,
  "iso_frac": 0.05,
  "stf": {"stf": "resonator", "tau": 4.2, "fres": 2.1},
  "snr_db": 12.3,
  "bandpass_hz": [0.2, 20.0],
  "quantity": "velocity",
  "dt_s": 0.025,
  "n_channels": 12,
  "n_samples": 3600,
  "t_start_rel_source_s": -15.0,
  "onset_frac": 0.23,
  "stations": [
    {"sta": "S00", "lat": 50.42, "lon": 7.31, "dist_m": 8500.0, "az_deg": 45.0}
  ],
  "phases_rel_source_s": {
    "S00": {"tP": 1.8, "tS": 3.2, "dist_m": 8500.0}
  },
  "channel_codes": [".S00..Z", ".S00..N", ".S00..E"]
}
```

### Notes

- `magnitude` and `depth_m` are `null` for NOISE events.
- `t_start_rel_source_s` is the window start time relative to the source origin time.
  P-onset position = `(tP - t_start_rel_source_s) / (n_samples * dt_s)`.
- `phases_rel_source_s` may be empty for NOISE; `tP` / `tS` may be `null`
  if the phase is outside the window.
- STF parameters depend on the family; see `grapheq/data/stf.py` → `STF_MIX`.

## `gen_config.json`

Written by the generator alongside the dataset for full reproducibility:

```json
{
  "config": { ... GenConfig fields ... },
  "seed": 42,
  "store_id": "my_dlf_store",
  "n_events": 500,
  "n_ok": 498
}
```
