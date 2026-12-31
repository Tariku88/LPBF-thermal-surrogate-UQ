"""Process-condition sets for the 3D UQ study (Phase 2).

The K=4 ensemble (train3d/ens_m*) was trained over the WHOLE upstream input box
(physics collocation and FD warm data both cover it), so in 3D there is no inner
"training box" as in paper 3: in-box = in-distribution, and every shift tier lies
OUTSIDE the box along pre-declared directions.

Six active parameters (P W, v mm/s, Goldak a, b, cf, cr in mm). k and rho*cp are
network inputs but play no part in the physics (vestigial), so they are fixed at
the box midpoints for every condition.

Groups
  calib   in-box, used ONLY to fit each UQ arm's scalar(s)
  interp  in-box, held out (in-distribution test)
  extrap  ONE parameter group outside the box by a moderate margin, the rest in-box
  far     TWO parameter groups outside the box, larger margins (strong shift)
The spatial split (fit near the source, score far from it) is defined on the
interp conditions in the analysis script, not here.

Draws are Latin-hypercube in the stated ranges from fixed seeds, in a fixed order.
Physics screen (pre-declared): a candidate is kept only if its dx=0.02 FD peak is
<= SCREEN_PEAK (the model has no vaporisation physics, and UMAX=3000), and >= the
melting point for extrap/far (a shift that never melts is not a hard case). Rejected
candidates are logged, and the next candidate in the seeded stream is used.
"""
import numpy as np

K_MID, RC_MID = 0.0125, 0.0035
NAMES = ("P", "v", "a", "b", "cf", "cr")
BOX = {"P": (50.0, 160.0), "v": (500.0, 1500.0), "a": (0.02, 0.08), "b": (0.02, 0.2),
       "cf": (0.02, 0.08), "cr": (0.02, 0.3)}
SCREEN_PEAK, T_MELT = 2800.0, 1345.0
# Narrow beams (a or cf below FINE_AXIS) need dx=0.005 references (gate in the plan).
FINE_AXIS = 0.02

# Each direction: ranges overriding BOX for the shifted parameters; everything else in-box.
EXTRAP_DIRS = {
    "P_high":   {"P": (170.0, 195.0)},
    "P_low":    {"P": (30.0, 45.0)},
    "v_high":   {"v": (1600.0, 1850.0)},
    "v_low":    {"v": (350.0, 450.0)},
    "beam_wide": {"a": (0.09, 0.12), "cf": (0.09, 0.12)},
    "beam_narrow": {"a": (0.012, 0.016), "cf": (0.012, 0.016)},
    "pool_deep": {"b": (0.22, 0.28), "cr": (0.33, 0.42)},
}
FAR_DIRS = {
    "Phigh_vhigh":   {"P": (185.0, 230.0), "v": (1650.0, 2000.0)},
    "Plow_vlow":     {"P": (25.0, 40.0), "v": (300.0, 420.0)},
    "Phigh_wide":    {"P": (180.0, 220.0), "a": (0.10, 0.14), "cf": (0.10, 0.14)},
    "vhigh_narrow":  {"v": (1600.0, 1900.0), "a": (0.010, 0.015), "cf": (0.010, 0.015)},
    "vlow_deep":     {"v": (330.0, 450.0), "b": (0.24, 0.32), "cr": (0.36, 0.50)},
    "Plow_wide":     {"P": (25.0, 42.0), "a": (0.10, 0.14), "cf": (0.10, 0.14)},
}
N = {"calib": 8, "interp": 12, "extrap_per_dir": 3, "far_per_dir": 2}
SEEDS = {"calib": 20261222, "interp": 20261223, "extrap": 20261224, "far": 20261225}


def _lhs(rng, ranges, n):
    """n Latin-hypercube points in the given {name: (lo, hi)} ranges, columns in NAMES order."""
    out = np.empty((n, len(NAMES)))
    for j, k in enumerate(NAMES):
        lo, hi = ranges[k]
        out[:, j] = lo + (rng.permutation(n) + rng.random(n)) / n * (hi - lo)
    return out


def candidates(group, direction=None, n=40):
    """Seeded candidate stream for a group (and direction); the screen picks from its head."""
    if group in ("calib", "interp"):
        return _lhs(np.random.default_rng(SEEDS[group]), BOX, n)
    dirs = EXTRAP_DIRS if group == "extrap" else FAR_DIRS
    k = sorted(dirs).index(direction)
    rng = np.random.default_rng([SEEDS[group], k])
    return _lhs(rng, {**BOX, **dirs[direction]}, n)


def to_input(c):
    """(P, v, a, b, cf, cr) -> the 8 network parameter inputs (k, rho_cp, P/1000, v/1000, a, b, cf, cr)."""
    P, v, a, b, cf, cr = c
    return [K_MID, RC_MID, P / 1000.0, v / 1000.0, a, b, cf, cr]


def outside(c):
    """Names of parameters outside BOX."""
    return [k for k, x in zip(NAMES, c) if not (BOX[k][0] <= x <= BOX[k][1])]


def check(design):
    """Validate a selected design {group: [{"c": [...], "dir": ...}, ...]}. Returns a list of problems."""
    bad, seen = [], set()
    for g, rows in design.items():
        for r in rows:
            c, d = tuple(round(x, 6) for x in r["c"]), r.get("dir")
            if c in seen:
                bad.append("duplicate %s" % (c,))
            seen.add(c)
            out = outside(c)
            if g in ("calib", "interp") and out:
                bad.append("%s %s outside box: %s" % (g, c, out))
            if g in ("extrap", "far"):
                want = set((EXTRAP_DIRS if g == "extrap" else FAR_DIRS)[d])
                grp = {"a": "beam", "cf": "beam", "b": "pool", "cr": "pool"}
                if set(out) != want:
                    bad.append("%s/%s %s: outside=%s, declared=%s" % (g, d, c, out, sorted(want)))
                if g == "extrap" and len({grp.get(k, k) for k in out}) != 1:
                    bad.append("extrap %s shifts more than one group" % (c,))
                if g == "far" and len({grp.get(k, k) for k in out}) != 2:
                    bad.append("far %s does not shift exactly two groups" % (c,))
    return bad
