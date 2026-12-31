"""Process-condition sets for Phase 3 (3D): NEW draws, same box, directions and screen as Phase 2.

Everything except the seeds and group sizes is imported unchanged from conditions_3d (Phase 2,
frozen). New seeds give conditions the Phase 2 analysis, the post-hoc diagnostic and the Phase 3
development work have never seen. Group sizes are larger than in Phase 2 for tighter intervals:
calib 12, interp 32, extrap 2 per direction (14), far 6 per direction (36).

The design was first drawn with interp 16 and far 3 per direction; a development power check on the Phase 2
data (before any Phase 3 test data existed) led to doubling both. The streams are prefix-stable, so the
first draws are unchanged; FAR_INITIAL keeps their names (far_00..far_17) and appends the new ones.
"""
import numpy as np
from .conditions_3d import (K_MID, RC_MID, NAMES, BOX, SCREEN_PEAK, T_MELT, FINE_AXIS,   # noqa: F401
                            EXTRAP_DIRS, FAR_DIRS, _lhs, to_input, outside, check)

N = {"calib": 12, "interp": 32, "extrap_per_dir": 2, "far_per_dir": 6}
FAR_INITIAL = 3
SEEDS = {"calib": 20261301, "interp": 20261302, "extrap": 20261303, "far": 20261304}


def candidates(group, direction=None, n=40):
    """Seeded candidate stream for a group (and direction); the screen picks from its head."""
    if group in ("calib", "interp"):
        return _lhs(np.random.default_rng(SEEDS[group]), BOX, n)
    dirs = EXTRAP_DIRS if group == "extrap" else FAR_DIRS
    k = sorted(dirs).index(direction)
    rng = np.random.default_rng([SEEDS[group], k])
    return _lhs(rng, {**BOX, **dirs[direction]}, n)
