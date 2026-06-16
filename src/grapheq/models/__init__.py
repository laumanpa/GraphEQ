# Importing this package registers all built-in encoders and heads.
# Submodules (gnn.py, encoders.py, heads.py) can then look them up from
# the registry without needing direct cross-imports.
from . import encoders  # registers "wave"
from . import heads     # registers "classify", "p_onset", "magnitude"

