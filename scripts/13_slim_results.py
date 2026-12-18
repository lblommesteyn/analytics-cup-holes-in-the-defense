"""Stage 13: small copies of the event tables with only what submission.ipynb reads (keeps the repo light)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spaceholes.config import OUT_DIR  # noqa: E402

METRICS = ["prob_emp_A_tau0.5", "prob_emp_A_hole", "prob_emp_A_occ", "kin_emp_A_tau0.5", "vor_emp_A_tau0.5", "handler_ndd", "off_hull"]
d = pd.read_parquet(OUT_DIR / "event_deltas.parquet")
keep = ["game_id", "kind", "event_id", "frame", "chance_idx", "bhrDefType", "scrDefType", "locationType", "cutterDefType", "distance"]
keep += [f"{m}__delta" for m in METRICS] + ["prob_emp_A_tau0.5__n_valid"]
d[keep].to_parquet(OUT_DIR / "event_deltas_slim.parquet", index=False)
z = np.load(OUT_DIR / "event_curves.npz", allow_pickle=True)
np.savez_compressed(OUT_DIR / "event_curves_slim.npz", offs=z["offs"], kind=z["kind"].astype(str),
                    **{m: z[m].astype(np.float32) for m in ("prob_emp_A_tau0.5", "vor_emp_A_tau0.5")})
print("slim tables written")
