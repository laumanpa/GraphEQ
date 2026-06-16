"""Central registry for pluggable extension points.

Extension points
----------------
``"edge_feature"``      np-level callables that append floats to each edge.
``"node_normalizer"``   np-level callable that normalises a (3, T) trace.
``"encoder"``           nn.Module subclass for waveform → node embedding.
``"loss"``              torch-level callable for one loss term.
``"stf"``               Source-time-function family for synthetic generation.

Registering a custom edge feature (example)
--------------------------------------------
::

    from grapheq.registry import register
    import numpy as np

    @register("edge_feature", "my_energy_ratio", dim=2)
    def my_energy_ratio(arr_i, arr_j, dt, meta_i, meta_j):
        \"\"\"Return two floats: energy ratio per band.\"\"\"
        e_i = float(np.mean(arr_i ** 2))
        e_j = float(np.mean(arr_j ** 2))
        ratio = e_i / max(e_j, 1e-12)
        return [float(np.log1p(ratio)), float(np.log1p(1.0 / ratio))]

Add it to the YAML config::

    features:
      edge: [geodesic, coherence_cc, my_energy_ratio]
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

# kind -> name -> (object, metadata-dict)
_reg: Dict[str, Dict[str, Tuple[Any, Dict[str, Any]]]] = {}


def register(kind: str, name: str, **meta: Any):
    """Decorator factory.  Registers *obj* under (*kind*, *name*).

    Extra keyword arguments become queryable metadata (e.g. ``dim=4``).

    Usage::

        @register("edge_feature", "my_feat", dim=3)
        def my_feat(arr_i, arr_j, dt, meta_i, meta_j): ...
    """
    def decorator(obj: Any) -> Any:
        _reg.setdefault(kind, {})[name] = (obj, meta)
        return obj
    return decorator


def lookup(kind: str, name: str) -> Any:
    """Return the registered object for (*kind*, *name*)."""
    try:
        return _reg[kind][name][0]
    except KeyError:
        available = list(_reg.get(kind, {}).keys())
        raise KeyError(
            f"No {kind!r} named {name!r} in the registry. "
            f"Available: {available}"
        ) from None


def meta_of(kind: str, name: str) -> Dict[str, Any]:
    """Return the metadata dict for (*kind*, *name*)."""
    try:
        return _reg[kind][name][1]
    except KeyError:
        return {}


def dim_of(kind: str, name: str) -> int:
    """Return the ``dim`` metadata entry (0 if not declared)."""
    return int(meta_of(kind, name).get("dim", 0))


def total_dim(kind: str, names: List[str]) -> int:
    """Sum of ``dim`` for a list of registered names."""
    return sum(dim_of(kind, n) for n in names)


def list_names(kind: str) -> List[str]:
    """Return all registered names for *kind*."""
    return list(_reg.get(kind, {}).keys())
