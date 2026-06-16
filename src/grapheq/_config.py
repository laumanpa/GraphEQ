"""Config file loading and CLI override utility."""
from __future__ import annotations

from typing import Any, Dict


def load(path: str) -> Dict[str, Any]:
    """Load a YAML config file. Returns empty dict on missing file."""
    try:
        import yaml
    except ImportError as e:
        raise ImportError("pyyaml is required: pip install pyyaml") from e
    with open(path) as f:
        return yaml.safe_load(f) or {}


def get(cfg: dict, *keys: str, override=None, default=None) -> Any:
    """Return *override* if not None, else traverse cfg[keys…], else *default*.

    Usage::

        epochs = get(cfg, "training", "epochs", override=args.epochs, default=30)
    """
    if override is not None:
        return override
    d = cfg
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d if d is not None else default


def resolve_device(value: str) -> str:
    """Resolve 'auto' to 'cuda' or 'cpu' based on torch availability."""
    if value == "auto":
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return value
