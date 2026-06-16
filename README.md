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
├── registry.py         # Central plug-in registry (@register / lookup / total_dim)
├── _config.py          # YAML loader and CLI-override helper
├── data/
│   ├── schema.py       # Graph dataclass, CLASSES, geometry helpers
│   ├── io.py           # build_graph, SeismoGraphDataset, collate_graphs
│   ├── synthesis.py    # Domain-randomised waveform generator (Pyrocko GF)
│   ├── stf.py          # STF families — all registered, mix configurable in YAML
│   └── noise.py        # RealNoisePool, noise extraction, noise generation
├── features/
│   ├── geometry.py     # Registered edge feature: "geodesic"
│   ├── coherence.py    # Registered edge feature: "coherence_cc"
│   └── normalize.py    # Registered node normaliser: "waveform_mad"
├── models/
│   ├── encoders.py     # Registered encoder: "wave" (1-D CNN); ScatteringEncoder (WST)
│   └── gnn.py          # EdgeMessagePassing, SeismoGNN
├── train/
│   ├── losses.py       # Registered loss terms: cross_entropy, p_onset_mse, magnitude_nll
│   └── loop.py         # run_epoch (loss_spec-driven), split_loaders, save_training_log
├── evaluate/
│   ├── metrics.py      # Confusion matrix, PR curve, detection vs. SNR/magnitude
│   └── plots.py        # Diagnostic figures
└── viz/
    └── figures.py      # Training history plot
```

Scripts in `scripts/` are thin CLI wrappers that call into the package.  No business logic lives there.

---

## Extending the framework

Every major component is registered by name and referenced from the YAML config.  Adding a new variant is two steps: write a function or class, register it, add the name to the config.

### Adding an edge feature

```python
# my_features.py — import this before training
from grapheq.registry import register
import numpy as np

@register("edge_feature", "spectral_ratio", dim=2)
def spectral_ratio(arr_i, arr_j, dt, meta_i, meta_j):
    """Energy ratio between LF and HF bands — 2 floats per edge."""
    def band_energy(x, flo, fhi):
        from scipy.signal import butter, lfilter
        nyq = 0.5 / dt
        b, a = butter(4, [flo / nyq, fhi / nyq], btype="band")
        xf = lfilter(b, a, x[0])          # Z component
        return float(np.mean(xf ** 2)) + 1e-12
    lf_i = band_energy(arr_i, 0.5, 3.0)
    hf_i = band_energy(arr_i, 3.0, 10.0)
    lf_j = band_energy(arr_j, 0.5, 3.0)
    hf_j = band_energy(arr_j, 3.0, 10.0)
    return [float(np.log(lf_i / hf_i)), float(np.log(lf_j / hf_j))]
```

```yaml
# configs/default.yaml
features:
  edge: [geodesic, coherence_cc, spectral_ratio]
```

The `dim` value must match the length of the returned list exactly — it is used to pre-compute `edge_dim` for the model MLP sizes.

**Signature contract for edge features:**

```python
def fn(arr_i, arr_j, dt, meta_i, meta_j) -> List[float]
# arr_i, arr_j : (3, T) float32 raw waveforms
# dt           : sampling interval in seconds
# meta_i/j     : station metadata dict (keys: lat, lon, dist_m, az_deg, …)
```

### Adding a node normaliser

```python
@register("node_normalizer", "waveform_std")
def waveform_std(arr, meta):
    """Plain std normalisation (less robust than MAD but faster)."""
    sigma = max(float(arr.std()), 1e-6)
    return (arr / sigma).astype("float32"), sigma
```

```yaml
features:
  node_normalizer: waveform_std
```

**Signature contract:** `(arr: (3,T) float32, meta: dict) -> (normalised_arr, sigma: float)`

### Adding a loss term

```python
from grapheq.registry import register
import torch, torch.nn.functional as F

@register("loss", "focal")
def focal_loss(outputs, batch):
    """Focal loss — down-weights easy NOISE examples."""
    gamma = 2.0
    ce = F.cross_entropy(outputs["logits"], batch["y"], reduction="none")
    return ((1 - torch.exp(-ce)) ** gamma * ce).mean()
```

```yaml
training:
  loss_terms:
    - name: focal
      weight: 1.0
    - name: p_onset_mse
      weight: 0.2
    - name: magnitude_nll
      weight: 0.5
```

**Signature contract:** `(outputs: dict, batch: dict) -> scalar Tensor`

`outputs` keys: `logits`, `node_onset`, `mag_pred`, `mag_logvar` (the latter three may be `None`).

### Adding a waveform encoder

```python
from grapheq.registry import register
import torch.nn as nn

@register("encoder", "deep_cnn")
class DeepCNN(nn.Module):
    def __init__(self, emb_dim=64, **kwargs):
        super().__init__()
        ...
        self._out_dim = emb_dim
        self._feat_dim = 128   # intermediate feature size for aux/mag heads
                               # set to 0 to disable those heads

    @property
    def out_dim(self): return self._out_dim
    @property
    def feat_dim(self): return self._feat_dim

    def forward(self, x):      # x: (N, 3, T)
        ...
        return h, f            # h: (N, out_dim), f: (N, feat_dim, T') or None
```

```yaml
model:
  encoder: deep_cnn
```

### Adding an STF family

```python
from grapheq.registry import register

@register("stf", "brune")
def stf_brune(gf, rng, event_class, cfg):
    """Brune source model."""
    fc = rng.uniform(1.0, 10.0)
    dur = 1.0 / fc
    return gf.TriangularSTF(duration=dur), {"stf": "brune", "fc": fc}
```

```yaml
synthesis:
  stf_mix:
    VT: {brune: 0.5, yoffe: 0.3, triangular: 0.2}
    LF: {resonator: 0.5, multimode: 0.3, brune: 0.2}
```

---

## Key design choices

**Graph representation** — Each window is a fully-connected graph over stations.  Edge features are composed from a list of registered extractors (`features.edge` in the config).  The default is `[geodesic]`; adding `coherence_cc` enables cross-correlation features.  Node features are 3-component waveforms processed by the registered node normaliser (`features.node_normalizer`, default `waveform_mad`).

**Encoders** — The primary encoder is looked up by name from the registry (`model.encoder`, default `"wave"` — a 1-D strided CNN).  An optional parallel Wavelet Scattering Transform path (`model.use_wst: true`, requires `scatseisnet`) provides translation-stable multi-scale features.

**Magnitude head** — When `model.use_mag: true` a per-node heteroscedastic Gaussian head estimates magnitude and uncertainty.  Per-node predictions are aggregated via inverse-variance weighting.  The log-amplitude and log-distance side-channel (`node_amp`) carries the amplitude information that per-node normalisation otherwise discards.

**Domain randomisation** — STF families are registered individually and drawn from class-specific mixtures configurable in `synthesis.stf_mix`.  Onset position is randomised within the window.  Real station noise (`synthesis.real_noise_dir`) replaces the synthetic 1/f model when provided.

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
