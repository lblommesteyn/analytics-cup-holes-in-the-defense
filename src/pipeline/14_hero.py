"""Stage 14: the hero animation for the README and notebook.

The 'drive relocates hole' case study from stage 5 (chosen by rule: 85th-97th percentile gain among drives with
clean tracking). Three defenders collapse on the drive and a hole opens on the weak side.
Writes figures/hero_drive.gif and figures/hero_drive_still.png.
"""

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

spec = importlib.util.spec_from_file_location("social", HERE / "09_social_media.py")
social = importlib.util.module_from_spec(spec)
spec.loader.exec_module(social)

social.render(188630, 24725, 2.0, 4.0, "hero_drive", title="A drive pulls the defense in, and a hole opens on the weak side",
              event_label="the drive", hole_xy=(0, 0), still_t=1.4)
