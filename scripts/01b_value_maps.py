"""Stage 1b: write the leave-one-game-out empirical value maps for all games to one file.

Stage 1 can be run one game per process; each process only knows its own map, so this collects them.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spaceholes.config import CACHE_DIR, GAME_IDS  # noqa: E402
from spaceholes.io import load_events  # noqa: E402
from spaceholes.value import fit_empirical_value  # noqa: E402

shots = {g: load_events(g)["shots"] for g in GAME_IDS}
maps = {}
for g in GAME_IDS:
    others = pd.concat([shots[o] for o in GAME_IDS if o != g], ignore_index=True)
    maps[str(g)], _ = fit_empirical_value(others, bandwidth=5.0, prior_weight=4.0)
np.savez_compressed(CACHE_DIR / "value_maps_loo.npz", **maps)
print("value maps:", len(maps))
