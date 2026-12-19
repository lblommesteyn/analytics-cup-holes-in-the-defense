# Pipeline

Run from the repository root, in order. Each stage reads the previous stages' outputs in `results/` and `cache/`.

| Stage | What it does |
|---|---|
| `01_compute_fields.py [game ...]` | control fields, H summaries and baseline features at 5 Hz (about 10 min per game; run games in parallel) |
| `01b_value_maps.py` | collects the leave-one-game-out value maps |
| `02_event_analysis.py` | change in A around every SkillCorner event and a no-action null |
| `03_validation.py` | held-out-by-game prediction of the next 3 s |
| `04_robustness.py` | ablations on 1,010 event windows |
| `05_case_studies.py` | possession panels chosen by rule |
| `07_action_values.py` | action and coverage values with bootstrap CIs |
| `08_hole_lifetimes.py` | hole tracking on trusted frames |
| `12_deeper_questions.py` | passes and openness, who leaves the holes (with base rates), openness and makes |
| `13_slim_results.py` | small tables for the notebook |
| `14_hero.py` | the hero animation (uses `09_social_media.py`) |
| `15_figures.py` | the figure set |
| `16_shot_quality.py` | decomposition of SkillCorner's shotQuality |
| `17_coverage_controls.py` | coverage differences with game and ball-handler fixed effects |
| `make_notebook.py` | builds `submission.ipynb` |

`legacy/` holds earlier exploratory stages (original figure set, lane-width prototype) kept for reference.
