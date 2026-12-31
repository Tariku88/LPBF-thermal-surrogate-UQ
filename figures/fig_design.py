"""Study design (top row, in the order of time) and the bias-corrected conformal interval (bottom row)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arm_style as S  # noqa: E402,F401  (puts the drawing library on the path)
import paperfig as pf  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(S.FIGDIR, "fig_design.png")

f = pf.PaperFig.from_profile(S.PROFILE, H=196)
Y1, Y2 = 52, 150
X0, X1 = 12, f.W - 12

# ---- top row: order of the evidence
top = ["Training\nconditions", ("Four-member\nensemble", "model"), "Freeze\nplan", "Score\nResCUE",
       "Diagnose\nfailure", "Freeze\nplan", "Score BCC on\nnew conditions"]
spec = [(t,) if isinstance(t, str) else t for t in top]
widths = [f.size_of(s[0])[0] for s in spec]
gap = (X1 - X0 - sum(widths)) / (len(spec) - 1)
assert gap >= 26, gap
x, nodes = X0, []
h = max(f.size_of(s[0])[1] for s in spec)
for i, s in enumerate(spec):
    n = f.block(x, Y1, s[0], role=s[1] if len(s) > 1 else "plain", dashed=(i == 0), h=h)
    nodes.append(n)
    x = n.x2 + gap
for a, b in zip(nodes[:-1], nodes[1:]):
    f.link(a.r(), b.l(), "h")
trn, ens, fr1, sc1, dia, fr2, sc2 = nodes
f.caption(fr1.cx, fr1.y - 10, "hashed")
f.caption(fr2.cx, fr2.y - 10, "hashed")

PAD = (8, 22, 8, 12)
f.cluster("Surrogate", [trn, ens], pad=PAD)
f.cluster("Study 1", [fr1, sc1], pad=PAD)
f.cluster("Retrospective", [dia], pad=PAD)
f.cluster("Study 2", [fr2, sc2], pad=PAD)

# ---- bottom row: the interval at a query point, fitted on the calibration conditions
cal = f.block(X0, Y2, "Calibration\nreferences", dashed=True, h=h)
off = f.block(0, Y2, "Regime\noffsets $\\delta_k$", role="key", cx=ens.cx, h=h)
itv_w = f.size_of("Interval\n$\\tilde\\mu\\pm m_p\\,s$")[0]
cor_w, con_w = f.size_of("Corrected\nmean $\\tilde\\mu$")[0], f.size_of("Spread\nconformal")[0]
g = (sc2.cx - itv_w / 2 - off.x2 - cor_w - con_w) / 3.0
cor = f.block(off.x2 + g, Y2, "Corrected\nmean $\\tilde\\mu$", h=h)
con = f.block(cor.x2 + g, Y2, "Spread\nconformal", h=h)
itv = f.block(con.x2 + g, Y2, "Interval\n$\\tilde\\mu\\pm m_p\\,s$", role="result", h=h)
f.link(cal.r(), off.l(), "h")
f.link(off.r(), cor.l(), "h")
f.link(cor.r(), con.l(), "h", label="$\\tilde\\mu$")
f.link(con.r(), itv.l(), "h", label="$m_p$")
p = f.link(ens.b(), off.t(at=ens.cx), "v")
f.signal(p[0], p[1], "$\\mu,\\,s$")
f.cluster("BCC interval", [cal, itv], pad=(10, 14, 10, 12))
f.link(itv.t(), sc2.b(at=itv.cx), "v", dashed=True)
f.legend_key(itv.cx - 128, 0.5 * (Y1 + Y2) - 2, "fixed before Study 2")

os.makedirs(os.path.dirname(out), exist_ok=True)
f.save(out)
print("wrote", out)
