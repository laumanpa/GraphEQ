**Was am jetzigen Stand strukturell schief läuft**

Drei Probleme, die mir auffallen.

Erstens: `gnn_detector.py` ist mit fast 1000 Zeilen ein gewachsener Container, in dem Graph-Bau, Dataset, drei Encoder, Message Passing, Heads, Trainings-Loop und CLI alle nebeneinander leben. Das war für die Iterationsphase gut — alles an einem Ort, schnell zu ändern. Aber `evaluate_gnn.py` und `realdata_detect.py` importieren *aus diesem Skript* die Modell-Klassen und Hilfsfunktionen. Das macht das Skript implizit zur Bibliothek — was es nicht ist und nicht sein sollte.

Zweitens: das `event_*.npz`/`catalog.jsonl`-Schema ist *nirgends formal dokumentiert*. Es ist implizit definiert durch das, was `dlf_lf_waveform_generator.py` schreibt und `gnn_detector.build_graph` liest. Wenn jemand morgen einen neuen Detektor schreiben will, muss er Code lesen, um zu verstehen, was im Datensatz drin ist. Genau das passiert auch jetzt schon: `extract_noise.py` und `generate_noise.py` haben das Schema teilweise re-implementiert, mit Drift.

Drittens: kein Test-Harness, keine festen Schnittstellen-Verträge. Wenn ich `normalize_node` ändere (was wir mehrfach getan haben), brechen drei andere Skripte still. Das hast du beim letzten Mal gesehen — `build_graph_from_arrays` produzierte den falschen `Graph`-Datentyp, weil das Schema dort nicht nachgezogen wurde.

**Was ein gutes Repository für dieses Projekt liefern sollte**

Statt einer Tool-Sammlung würde ich es als *Python-Package mit klaren Modulen* organisieren. Die zentrale Idee: jeder Schritt der Pipeline ist ein Modul mit definiertem Input- und Output-Schema, und die CLI-Skripte werden zu dünnen Wrappern, die Module zusammensetzen.

```
GraphEQ/
├── README.md                 # Hauptdokumentation, eine Seite, ehrlich
├── CITATION.cff              # damit Leute es zitieren können
├── LICENSE                   # MIT oder Apache-2, was Anthropic-üblich ist
├── pyproject.toml            # Package-Metadaten, dependencies, dev-dependencies
├── .github/
│   └── workflows/
│       └── tests.yml         # CI: ruff lint + pytest auf Toy-Daten
├── docs/
│   ├── data_schema.md        # das Event-Schema formal dokumentiert
│   ├── architecture.md       # was die Module tun, warum
│   ├── tutorials/
│   │   ├── 01_quickstart.md
│   │   ├── 02_real_data.md
│   │   └── 03_extending.md
│   └── papers/               # die zwei Theorie-PDFs gehören dazu
├── src/
│   └── grapheq/            # *Package*, nicht lose Skripte
│       ├── __init__.py
│       ├── data/             # Daten-Erzeugung und -Lesen
│       │   ├── __init__.py
│       │   ├── schema.py     # Graph, EventLabel als dataclasses
│       │   ├── synthesis.py  # ehem. dlf_lf_waveform_generator.py
│       │   ├── stf.py        # alle STF-Klassen + STF_MIX
│       │   ├── noise.py      # extract_noise + generate_noise
│       │   └── io.py         # npz/jsonl-Lesen/Schreiben
│       ├── features/
│       │   ├── __init__.py
│       │   ├── coherence.py  # coherence_features
│       │   └── normalize.py  # normalize_node, fix_length
│       ├── models/
│       │   ├── __init__.py
│       │   ├── encoders.py   # WaveEncoder, ScatteringEncoder
│       │   ├── gnn.py        # SeismoGNN, EdgeMessagePassing
│       │   └── heads.py      # Class/Onset/Magnitude Heads
│       ├── train/
│       │   ├── __init__.py
│       │   ├── loop.py       # run_epoch, best-checkpoint, history JSON
│       │   └── losses.py     # CE/Huber/Heteroscedastic NLL
│       ├── evaluate/
│       │   ├── __init__.py
│       │   ├── metrics.py
│       │   └── plots.py
│       ├── inference/
│       │   ├── __init__.py
│       │   ├── sliding.py    # Sliding-Window über SDS
│       │   ├── matching.py   # Katalog-Abgleich
│       │   └── post.py       # Clustering, Magnitude-Aggregation
│       └── viz/              # alle plot_* + viewer
│           ├── __init__.py
│           ├── waveforms.py
│           ├── stf_overview.py
│           └── figures.py
├── scripts/                  # dünne CLI-Wrapper, kein Geschäftslogik
│   ├── extract_noise.py
│   ├── generate_dataset.py
│   ├── train.py
│   ├── evaluate.py
│   ├── detect.py
│   └── build_presentation.py
├── tests/
│   ├── conftest.py           # Toy-Daten-Fixture
│   ├── test_schema.py        # Graph-Schema invariants
│   ├── test_synthesis.py     # eine Iteration des Generators läuft
│   ├── test_coherence.py     # Unit-Tests die wir schon haben
│   ├── test_model_forward.py
│   ├── test_io_roundtrip.py
│   └── test_e2e_smoke.py     # full pipeline auf Toy-Daten
├── configs/
│   ├── default.yaml          # alle Hyperparameter als YAML
│   ├── ablation_no_wst.yaml
│   └── eifel_production.yaml
└── examples/
    ├── notebooks/
    │   ├── 01_explore_synthesis.ipynb
    │   └── 02_inspect_model.ipynb
    └── data/                 # tiny toy dataset für tests + tutorials
```

**Was diese Struktur tatsächlich erkauft**

Die `src/GraphEQ/`-Struktur ist nicht Kosmetik. Sie macht drei wichtige Dinge möglich. Erstens, der Import wird `from GraphEQ.features.coherence import coherence_features` statt `from gnn_detector import coherence_features`. Das macht klar: das ist eine Bibliothek, kein Skript. Zweitens, Tests können einzelne Module isoliert testen, ohne den 1000-Zeilen-`gnn_detector.py` zu laden. Drittens, die Modulgrenzen geben dir natürliche Erweiterungspunkte — eine neue Encoder-Variante kommt nach `models/encoders.py`, eine neue Head-Variante nach `models/heads.py`. Keine Diskussion darüber, "wo gehört das hin?".

Das `scripts/`-Verzeichnis bleibt schlank: jedes Skript ist 30–80 Zeilen Argparse-CLI plus ein, zwei Aufrufe in die Bibliothek. Genau wie es sein soll.

**Das Datenschema verdient eigene Aufmerksamkeit**

Eine `data_schema.md` ist nicht kosmetisch. Sie ist das einzige Dokument, das beim Schreiben eines neuen Komponenten-Skripts gelesen werden muss. Etwa so:

```markdown
# Event Data Schema

Jeder Event ist genau zwei Dateien:

## event_<id>.npz
- `data`: float32 array, shape (n_channels, n_samples)
- `channel_codes`: str array of length n_channels, format `<net>.<sta>..<cha>`
- `dt`: float32 scalar, sampling interval in seconds
- `event_class`: str, one of {NOISE, VT, LF, DLF, HYBRID}

## catalog.jsonl (one line per event)
{
  "event_id": str,
  "event_class": str,
  "magnitude": float | null,    // null for NOISE
  "depth_m": float,             // 0 for NOISE
  "snr_db": float,
  "t_start_rel_source_s": float, // window start relative to source time
  "n_samples": int,
  "stations": [
    {"sta": str, "lat": float, "lon": float, "dist_m": float, "az_deg": float}
  ],
  "phases_rel_source_s": {
    "<sta>": {"tP": float, "tS": float, "dist_m": float}
  },
  "channel_codes": [str, ...],
  "stf": {"stf": str, ...}      // STF-family-specific parameters
}
```

Sobald das so dokumentiert ist, wird der Code selbst kürzer und sauberer: `EventLabel` als `@dataclass` mit `from_dict`/`to_dict` macht das Schema *im Code* explizit. Validierung kann mit `pydantic` oder einem JSON-Schema laufen.

**Konfiguration über YAML statt CLI-Argumente**

Mit elf `--use-...`-Flags ist die CLI an einer Grenze angekommen. Ein `configs/eifel_production.yaml` wäre lesbarer:

```yaml
dataset:
  dir: ./dataset_v4
  val_frac: 0.15

model:
  emb_dim: 64
  layers: 3
  use_coherence: true
  use_wst: true
  use_mag: true
  wst_dim: 32
  mag_weight: 0.5

training:
  epochs: 40
  batch_size: 32
  lr: 3e-4
  aux_weight: 0.2
  best_metric: combined

device: cuda
seed: 0
```

Aufruf wird zu `python scripts/train.py --config configs/eifel_production.yaml`. Die CLI bleibt für Overrides möglich (`--epochs 60`), aber das Standardvorgehen wird "config-getrieben". Das ist auch deshalb wichtig, weil deine `_history.json` dann die config mitschreibt, und ein Lauf vollständig reproduzierbar wird, indem man die config-Datei und den Seed teilt.

**Tests, die wirklich nützen**

Drei Test-Kategorien lohnen sich konkret. Erstens, *Schema-Invarianten*: jeder Graph hat die erwarteten Felder, jedes Label folgt dem JSON-Schema. Diese Tests fangen genau die Bugs ab, die wir mehrfach hatten (`build_graph_from_arrays` vergisst ein Feld). Zweitens, *Forward-Pass-Tests* mit Mini-Modellen: das Modell baut sich, der Forward-Pass gibt einen Tensor der richtigen Form. Eine einzelne Epoche auf einer Mini-Datei läuft durch ohne Crash. Drittens, ein *End-to-End-Smoke-Test*: 5 synthetische Events generieren, 1 Epoche trainieren, evaluieren, fertig. Das ist genau das Ding, das wir manuell mit `toy_log` mehrfach gemacht haben — als CI wäre das eine Versicherung gegen ungewollte Pipeline-Brüche.

**Was ich beim ersten Refactoring *nicht* machen würde**

Es gibt Versuchungen, die ich für falsch halte. Erstens, alles auf einen Schlag umbauen. Das ist Forschungssoftware — sie wächst weiter. Ein Refactoring, das einen Monat dauert und die wissenschaftliche Arbeit blockiert, ist nicht wertvoll. Besser: in zwei oder drei Schritten, mit funktionierender Software an jedem Zwischenstand.

Zweitens, zu viel Konfigurations-Abstraktion. Hydra, OmegaConf, eigene Plugin-Systeme — das ist alles aus großen ML-Stacks geliehen und für ein einzelnes Forschungsprojekt overkill. YAML-Datei plus `argparse` für Overrides reichen.

Drittens, GPU-Caching, MLFlow-Tracking, DVC für Daten-Versionierung — das wäre die nächste Reife-Stufe, aber jetzt verfrüht. Erst muss die Wissenschaft solide laufen.

**Konkreter Migrations-Vorschlag in drei Schritten**

*Schritt 1 (eine Sitzung, ~2 Stunden):* Ein `src/GraphEQ/`-Package mit `__init__.py` anlegen. Die größten gemeinsamen Funktionen — `Graph`-Dataclass, `coherence_features`, `normalize_node`, `geodesic_dist_az`, `STF_MIX` — in `GraphEQ.data.schema`, `eifel_dlf.features.coherence` usw. verschieben. In `gnn_detector.py` werden diese durch Imports ersetzt. Alle Tests laufen weiterhin. Die User-API ändert sich nicht.

*Schritt 2 (eine Sitzung):* `scripts/`-Verzeichnis anlegen, die heutigen Top-Level-Skripte dorthin verschieben. Eine `pyproject.toml` mit `[project.scripts]`-Entries, damit nach `pip install -e .` Befehle wie `eifel-train`, `eifel-detect` global verfügbar sind. Das `data_schema.md` und ein erstes `README.md` schreiben.

*Schritt 3 (eine Sitzung):* `pytest`-Setup mit Toy-Daten-Fixture. Die drei wichtigsten Tests schreiben: Schema-Roundtrip, Modell-Forward, End-to-End-Smoke. CI auf GitHub Actions, der die Tests laufen lässt.

Ab da kannst du weitere Module hinzufügen ohne dass das Repo aus dem Ruder läuft — neue STFs gehen nach `data/stf.py`, neuer Encoder nach `models/encoders.py`, neue Metrik nach `evaluate/metrics.py`.

Soll ich mit Schritt 1 anfangen — also das Skelett des Packages mit den ersten Modulen umsetzen? Das ist die invasivste Änderung im Lebenszyklus, aber sie zahlt sich danach mehrfach aus.