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

### Build the whole dataset in one step (recommended)

`build_dataset.py` runs noise-pool extraction, synthetic event generation, and NOISE-class graph generation as a single pipeline, keeping the shared acquisition parameters (inventory, sampling rate, window length, bandpass, station geometry) identical across all three stages.  Consistency there is what forces the network to learn EVENT vs. NOISE from the *waveform* rather than from a geometry/sampling/bandpass mismatch.

```bash
# Edit configs/build_dataset.yaml (inventory, store_id, sds_root, start/end, …)
python scripts/build_dataset.py --config configs/build_dataset.yaml

# Preview the plan without importing pyrocko/obspy or writing anything:
python scripts/build_dataset.py --config configs/build_dataset.yaml --dry-run

# Reuse an existing noise pool; only (re)build events + NOISE graphs:
python scripts/build_dataset.py --config configs/build_dataset.yaml --skip-extract
```

Each stage can be toggled via `pipeline.steps` in the config or the `--skip-extract` / `--skip-events` / `--skip-noise` flags.  The NOISE stage reads its window length and sampling interval back from the events that were actually generated, so the two classes can never drift apart.

The individual steps below remain available for running one stage in isolation.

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
| `build_dataset.py` | `configs/build_dataset.yaml` | `pipeline.inventory`, `synthesis.store_id`, `extraction.sds_root/start/end` |
| `train.py` | `configs/default.yaml` | `dataset.dir`, `training.*`, `model.*`, `device` |
| `evaluate.py` | `configs/evaluate.yaml` | `evaluation.ckpt`, `evaluation.dataset_dir` |
| `generate_dataset.py` | `configs/generate_dataset.yaml` | `synthesis.store_id`, `synthesis.n_events` |
| `extract_noise.py` | `configs/extract_noise.yaml` | `extraction.sds_root`, `extraction.start/end` |
| `generate_noise.py` | `configs/generate_noise.yaml` | `noise_generation.dataset_dir` |

CLI flags always override the config file.  Fields set to `~` (null) in a config are treated as unset and fall back to the script default.

---

## Graph caching and build performance

Building graphs from raw `.npz` files is the most time-consuming part of `train.py` startup.  Two config keys control it:

```yaml
dataset:
  cache: true       # cache each built graph to <dataset_dir>/.graph_cache/
  num_workers: 4    # parallel graph building (0 = serial)
```

**Disk cache** (`cache: true`, default).  Each graph is saved as a `.pt` file in `<dataset_dir>/.graph_cache/`.  The cache key hashes the edge feature names, node normaliser, window length T, and the `.npz` file's modification time — so if you change any of those, or replace a data file, the affected entries are automatically rebuilt.  On subsequent runs the entire dataset loads from cache and the build step takes seconds instead of minutes.

To force a full rebuild, either delete the `.graph_cache/` directory or set `cache: false` temporarily.

**Parallel building** (`num_workers: N`).  Set to the number of CPU cores you want to use.  Each graph is independent, so the speedup scales linearly with cores on a first build.  On a 16-core machine with `coherence_cc` enabled, `num_workers: 12` is typically 8–10× faster than serial.  Caching makes this a one-time cost: subsequent runs are instant regardless of `num_workers`.

**FFT-based cross-correlation.**  When `coherence_cc` is enabled, the edge feature computation uses FFT convolution (O(T log T)) instead of the direct algorithm (O(T²)).  For a 90-second window at 40 Hz (T = 3600 samples), this is ~300× faster per station pair and is the dominant speedup for coherence-enabled datasets.  No config change needed — it is always used.

**Development tip.**  During model development, use `edge: [geodesic]` (the default) to skip coherence and build graphs instantly.  Switch to `edge: [geodesic, coherence_cc]` only for final training runs.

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
│   ├── _scatter.py     # scatter_mean / scatter_max (shared utility)
│   ├── encoders.py     # Registered encoder: "wave" (1-D CNN); ScatteringEncoder (WST)
│   ├── heads.py        # Registered heads: "classify", "p_onset", "magnitude"
│   └── gnn.py          # EdgeMessagePassing, SeismoGNN (composes encoder + heads)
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

### Adding a model head

Heads are composable `nn.Module`s that consume the shared node/graph embeddings and contribute named predictions to the outputs dict.  Loss functions reference those predictions by key.

```python
from grapheq.registry import register
import torch, torch.nn as nn, torch.nn.functional as F

@register("head", "depth")
class DepthHead(nn.Module):
    def __init__(self, enc_out_dim, enc_feat_dim, **kwargs):
        super().__init__()
        # g_graph is cat(mean, max) of node embeddings → 2 * enc_out_dim
        self.mlp = nn.Sequential(
            nn.Linear(2 * enc_out_dim, enc_out_dim),
            nn.ReLU(),
            nn.Linear(enc_out_dim, 1),
        )

    def forward(self, h_node, g_graph, f, batch):
        return {"depth_pred": self.mlp(g_graph).squeeze(-1)}  # (B,)
```

Register a matching loss term (optional):

```python
@register("loss", "depth_mse")
def depth_mse_loss(outputs, batch):
    pred = outputs.get("depth_pred")
    if pred is None:
        return torch.tensor(0.0, device=outputs["logits"].device)
    mask = batch.get("depth_mask")
    if mask is None or not mask.any():
        return torch.tensor(0.0, device=pred.device)
    return F.mse_loss(pred[mask], batch["depth_target"][mask])
```

Activate in config:

```yaml
model:
  heads:
    - name: classify      # always required
    - name: p_onset       # P-arrival auxiliary supervision
    - name: depth         # your new head

training:
  loss_terms:
    - name: cross_entropy
      weight: 1.0
    - name: p_onset_mse
      weight: 0.2
    - name: depth_mse
      weight: 0.5
```

**Head constructor contract:**
- `__init__(self, enc_out_dim, enc_feat_dim, **kwargs)` — `enc_out_dim` is the node embedding size; `enc_feat_dim` is the intermediate CNN feature size (0 if unavailable — check before use)
- `forward(self, h_node, g_graph, f, batch) -> dict`
  - `h_node`: `(N, enc_out_dim)` node embeddings after all MP layers
  - `g_graph`: `(B, 2*enc_out_dim)` mean+max graph readout (for graph-level heads)
  - `f`: `(N, enc_feat_dim, T')` or `None` (intermediate CNN features)
  - `batch`: full collated batch dict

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

**Heads** — Any number of heads can be active simultaneously, configured via `model.heads`.  Built-ins: `classify` (graph-level 5-class logits, always required), `p_onset` (node-level P-arrival fraction), `magnitude` (per-graph heteroscedastic Gaussian NLL with inverse-variance aggregation across nodes).  Each head adds named keys to the outputs dict; loss functions reference those keys by name.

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
