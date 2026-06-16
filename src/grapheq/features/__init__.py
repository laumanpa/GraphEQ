"""Feature extractors — importing this package triggers all registry registrations."""
from .coherence import coherence_features, N_COHERENCE_FEATS
from .normalize import normalize_node, fix_length, group_by_station
from . import geometry   # registers "geodesic"
from . import coherence  # registers "coherence_cc"
from . import normalize  # registers "waveform_mad"

__all__ = [
    "coherence_features", "N_COHERENCE_FEATS",
    "normalize_node", "fix_length", "group_by_station",
]
