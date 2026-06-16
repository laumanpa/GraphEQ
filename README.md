# GraphEQ

A graph neural network framework for multi-station detection and classification of volcanic seismicity (NOISE / VT / LF / DLF / HYBRID).

Each time window is represented as a graph: stations are nodes, station pairs are edges.  The network learns cross-station coherence — the same information that array-based detectors exploit manually — without hand-crafted features.

---

## Quickstart

```bash
# Install (core dependencies only)
pip install -e .

# Full install including synthesis, noise extraction, and visualisation
pip install -e ".[synthesis,extraction,wst,viz]"
```

All scripts are driven by YAML config files.  Edit the file for your deployment once; pass individual overrides on the command line when needed.

### 1 — Extract real noise

```bash
# Edit configs/extract_noise.yaml (sds_root, inventory, start, end, out_dir, …)
python scripts/extract_noise.py --config configs/extract_noise.yaml

# Or supply required fields directly without touching the file:
python scripts/extract_noise.py --config configs/extract_noise.yaml \
    --sds-root /data/sds \
    --inventory "/data/stationxml/*.xml" \
    --start 2017-10-01T00:00:00 \
    --end 2017-10-08T00:00:00
```

### 2 — Generate synthetic training data

```bash
# Edit configs/generate_dataset.yaml (store_id, store_superdir, n_events, …)
python scripts/generate_dataset.py --config configs/generate_dataset.yaml

# Override individual values:
python scripts/generate_dataset.py --config configs/generate_dataset.yaml \
    --store-id my_dlf_store --n-events 500
```

### 3 — Add pure-noise events (negative class)

```bash
# Edit configs/generate_noise.yaml (dataset_dir, n_events, …)
python scripts/generate_noise.py --config configs/generate_noise.yaml

# Override:
python scripts/generate_noise.py --config configs/generate_noise.yaml \
    --dataset-dir ./dataset --n-events 500
```

### 4 — Train

```bash
# Edit configs/default.yaml (dataset.dir, training.epochs, model flags, …)
python scripts/train.py --config configs/default.yaml

# Override without editing the file:
python scripts/train.py --config configs/default.yaml --epochs 60 --lr 3e-4
```

### 5 — Evaluate

```bash
# Edit configs/evaluate.yaml (dataset_dir, ckpt, out_dir, …)
python scripts/evaluate.py --config configs/evaluate.yaml

# Override:
python scripts/evaluate.py --config configs/evaluate.yaml \
    --ckpt model.pt --target-fpr 0.05
```

---

## Configuration

Each script has a matching config file under `configs/`:

| Script | Config file | Key fields |
|---|---|---|
| `train.py` | `configs/default.yaml` | `dataset.dir`, `training.*`, `model.*`, `device` |
| `evaluate.py` | `configs/evaluate.yaml` | `evaluation.ckpt`, `evaluation.dataset_dir` |
| `generate_dataset.py` | `configs/generate_dataset.yaml` | `synthesis.store_id`, `synthesis.n_events` |
| `extract_noise.py` | `configs/extract_noise.yaml` | `extraction.sds_root`, `extraction.start/end` |
| `generate_noise.py` | `configs/generate_noise.yaml` | `noise_generation.dataset_dir` |

CLI flags always override the config file.  Fields set to `~` (null) in a config are treated as unset and fall back to the script default.

---

## Package structure

```
src/grapheq/
├── _config.py          # YAML loader and CLI-override helper
├── data/
│   ├── schema.py       # Graph dataclass, CLASSES, geometry helpers
│   ├── io.py           # build_graph, SeismoGraphDataset, collate_graphs
│   ├── synthesis.py    # Domain-randomised waveform generator (Pyrocko GF)
│   ├── stf.py          # Source-time-function families and sampling
│   └── noise.py        # RealNoisePool, noise extraction, noise generation
├── features/
│   ├── coherence.py    # Inter-station coherence features (Operator Framework)
│   └── normalize.py    # normalize_node, fix_length, group_by_station
├── models/
│   ├── encoders.py     # WaveEncoder (1-D CNN), ScatteringEncoder (WST)
│   └── gnn.py          # EdgeMessagePassing, SeismoGNN
├── train/
│   └── loop.py         # run_epoch, split_loaders, save_training_log
├── evaluate/
│   ├── metrics.py      # Confusion matrix, PR curve, detection vs. SNR/magnitude
│   └── plots.py        # Diagnostic figures
└── viz/
    └── figures.py      # Training history plot
```

Scripts in `scripts/` are thin CLI wrappers that call into the package.  No business logic lives there.

---

## Key design choices

**Graph representation** — Each window is a fully-connected graph over stations.  Edge features encode inter-station geometry (distance, sin/cos azimuth) and optionally cross-correlation coherence (`model.use_coherence: true`).  Node features are 3-component waveforms normalised with MAD to be robust against glitches.

**Encoders** — The default encoder is a 1-D strided CNN (`WaveEncoder`).  An optional parallel path runs a fixed Wavelet Scattering Transform (`model.use_wst: true`, requires `scatseisnet`) for translation-stable multi-scale features that help with emergent LF/DLF signals.

**Magnitude head** — When `model.use_mag: true` a per-node heteroscedastic Gaussian head estimates magnitude and uncertainty.  Per-node predictions are aggregated via inverse-variance weighting.  The log-amplitude and log-distance side-channel (`node_amp`) carries the amplitude information that per-node normalisation otherwise discards.

**Domain randomisation** — Source-time functions are drawn from class-specific mixtures (triangular / Yoffe / resonator / multi-mode / multi-sub-event).  Onset position is randomised within the window.  Real station noise (`synthesis.real_noise_dir`) replaces the synthetic 1/f model when provided.

---

## Data schema

See [docs/data_schema.md](docs/data_schema.md) for the full `event_*.npz` and `catalog.jsonl` field specification.

---

## Optional dependencies

| Extra | Required for | Install with |
|---|---|---|
| `synthesis` | Generating synthetic waveforms | `pip install -e ".[synthesis]"` |
| `extraction` | Extracting real noise from SDS | `pip install -e ".[extraction]"` |
| `wst` | Wavelet Scattering Transform encoder | `pip install -e ".[wst]"` |
| `viz` | Training plots, Rich progress bars | `pip install -e ".[viz]"` |
