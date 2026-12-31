"""Writes the result tables of the manuscript from the generated result files (no value is typed by hand).

Outputs, in paper_tables/: tab_study1.tex, tab_study2.tex, tab_tests.tex, tab_design.tex
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "paper_tables")
os.makedirs(OUT, exist_ok=True)
P2 = json.load(open(os.path.join(RES, "p3d_uq.json")))
P3 = json.load(open(os.path.join(RES, "p3f_uq.json")))
G = ["interp", "extrap", "far", "spatial"]


def num(x, nd=3):
    s = ("%." + str(nd) + "f") % x
    return "$-" + s[1:] + "$" if s.startswith("-") else s


def ci(c, nd=3):
    return "%s to %s" % (num(c[0], nd), num(c[1], nd))


def write(name, body):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        f.write(body)
    print("wrote", name)


# ---- design: group sizes of both studies
n2 = {g: len(v) for g, v in P2["conditions"].items()}
n3 = {g: len(v) for g, v in P3["conditions"].items()}
rows = [("Calibration", "calib", "inside the training box; used only to fit each method"),
        ("Interpolation", "interp", "inside the training box, independent draw"),
        ("Extrapolation", "extrap", "one parameter group outside the box, seven directions"),
        ("Far", "far", "two parameter groups outside the box, six directions")]
lines = ["%s & %d & %d & %s \\\\" % (lab, n2[k], n3[k], d) for lab, k, d in rows]
write("tab_design.tex", "\n".join(lines) + "\n")

# ---- study 1: CE (cov95) per group, ensemble arms
arms1 = [("ens_scale", "Global rescale"), ("ens_conf", "Plain conformal"), ("ens_conf_ens", "Spread conformal"),
         ("ens_conf_res", "Residual conformal"), ("ens_res_only", "Residual only"), ("ens_c3", "ResCUE")]
lines = []
for k, lab in arms1:
    cells = []
    for g in G:
        p = P2["groups"][g]["point"][k]
        cells.append("%s & %s" % (num(p["CE"]), num(p["cov95"])))
    lines.append("%s & %s \\\\" % (lab, " & ".join(cells)))
write("tab_study1.tex", "\n".join(lines) + "\n")

# ---- study 2: CE, cov95, IS95 per group
arms2 = [("scale", "Global rescale"), ("c3", "ResCUE"), ("conf", "Plain conformal"),
         ("conf_beta", "Spread conformal, additive $\\beta$"), ("mond_s", "Mondrian by spread"),
         ("mond_T", "Mondrian by regime"), ("floor_g", "Spread with floor"), ("conf_ens", "Spread conformal"),
         ("db_conf_ens", "BCC")]
lines = []
for k, lab in arms2:
    cells = []
    for g in G:
        p = P3["groups"][g]["point"][k]
        cells.append("%s & %s & %s" % (num(p["CE"]), num(p["cov95"]), num(p["IS95"], 1)))
    if k == "db_conf_ens":
        lines.append("\\midrule")
    lines.append("%s & %s \\\\" % (lab, " & ".join(cells)))
mae = []
for k, lab in (("conf_ens", "uncorrected"), ("db_conf_ens", "corrected")):
    mae.append("Mean absolute error, %s mean & \\multicolumn{3}{c}{%s} & \\multicolumn{3}{c}{%s} & "
               "\\multicolumn{3}{c}{%s} & \\multicolumn{3}{c}{%s} \\\\"
               % (lab, *[num(P3["groups"][g]["point"][k]["MAE"], 2) for g in G]))
write("tab_study2.tex", "\n".join(lines) + "\n\\midrule\n" + "\n".join(mae) + "\n")

# ---- pre-registered tests of study 2
V = P3["verdicts"]
T = [
    ("H1", "MAE, corrected minus raw mean", [V["H1_accuracy"][g] for g in G], 2, "upper bound $<0$ in all four",
     V["H1_accuracy"]["pass"]),
    ("H2", "IS95, BCC minus spread conformal", [V["H2_plugin_IS"]["conf_ens"]["interp"], None, None,
                                               V["H2_plugin_IS"]["conf_ens"]["spatial"]], 2,
     "upper bound $<0$ in interpolation and spatial", V["H2_plugin_IS"]["pass"]),
    ("H3", "CE, BCC minus spread conformal", [V["H3_CE_noninferior"][g] for g in G], 4,
     "upper bound $<+0.02$ in all four", V["H3_CE_noninferior"]["pass"]),
    ("H4", "CE, BCC minus spread conformal", [None, None, None, V["H4_spatial_CE"]["spatial"]], 4,
     "upper bound $<0$ in spatial", V["H4_spatial_CE"]["pass"]),
]
lines = []
for hid, what, cis, nd, rule, ok in T:
    cells = [ci(c, nd) if c is not None else "--" for c in cis]
    lines.append("%s & %s & %s & %s \\\\" % (hid, what, " & ".join(cells), "pass" if ok else "fail"))
write("tab_tests.tex", "\n".join(lines) + "\n")


# Melt-pool comparison with the measured tracks of Tang et al. (2024)
TG = json.load(open(os.path.join(RES, "tang_compare.json")))["processes"]
rows = []
for i, p in enumerate(TG, 1):
    f = lambda k, j: "%d" % round(p[k][j])
    bw, bd = p["bcc_band_width"], p["bcc_band_depth"]
    rows.append("%d & %d & %.1f & %d & %s & %s & %s & [%d, %d] & %d & %s & %s & %s & [%d, %d] \\\\"
                % (i, p["P"], p["v"], p["width"], f("fd_dx0.01", 0), f("released", 0), f("ens_mean", 0),
                   bw[0], bw[1], p["depth"], f("fd_dx0.01", 1), f("released", 1), f("ens_mean", 1), bd[0], bd[1]))
write("tab_tang.tex", "\n".join(rows) + "\n")


# Anchor-weight ablation: original against weaker-anchor ensemble
SO = json.load(open(os.path.join(RES, "abl_summary_orig.json")))
SA = json.load(open(os.path.join(RES, "abl_summary_abl.json")))
AU = json.load(open(os.path.join(RES, "abl_uq.json")))
def sg(x, nd=2):
    s = ("%+." + str(nd) + "f") % x
    return s.replace("-", "$-$")
def pair(r, a, b, nd=2):
    return ("%." + str(nd) + "f / %." + str(nd) + "f") % (r["groups"][G]["point"][a]["IS95"], r["groups"][G]["point"][b]["IS95"])
GL = {"interp": "Interp.", "extrap": "Extrap.", "far": "Far", "spatial": "Spatial"}
rows = ["Relative $L^2$ of the mean & Interp. & %.3f & %.3f \\\\" % (SO["interp"]["rel_l2_mean"], SA["interp"]["rel_l2_mean"])]
for i, G in enumerate(("interp", "extrap", "far")):
    rows.append("%s & %s & %.2f / %.2f & %.2f / %.2f \\\\" % ("MAE, raw / corrected (\\si{\\celsius})" if i == 0 else "",
                GL[G], SO[G]["mae"], SO[G]["mae_corr"], SA[G]["mae"], SA[G]["mae_corr"]))
rows.append("Mean error below \\SI{30}{\\celsius} (\\si{\\celsius}) & Interp., extrap., far & %s & %s \\\\"
            % (", ".join("%.2f" % SO[G]["cool_mean_err"] for G in ("interp", "extrap", "far")),
               ", ".join("%.2f" % SA[G]["cool_mean_err"] for G in ("interp", "extrap", "far"))))
rows.append("Regime offsets $\\delta_k$ (\\si{\\celsius}) & Calib. & %s & %s \\\\"
            % (", ".join(sg(x) for x in SO["shift"]), ", ".join(sg(x) for x in SA["shift"])))
for i, G in enumerate(("interp", "spatial")):
    rows.append("%s & %s & %.2f / %.2f & %.2f / %.2f \\\\" % ("Interval score, SC / BCC (\\si{\\celsius})" if i == 0 else "",
                GL[G], P3["groups"][G]["point"]["conf_ens"]["IS95"], P3["groups"][G]["point"]["db_conf_ens"]["IS95"],
                AU["groups"][G]["point"]["conf_ens"]["IS95"], AU["groups"][G]["point"]["db_conf_ens"]["IS95"]))
rows.append("CE, SC / BCC & Spatial & %.3f / %.3f & %.3f / %.3f \\\\" % (
    P3["groups"]["spatial"]["point"]["conf_ens"]["CE"], P3["groups"]["spatial"]["point"]["db_conf_ens"]["CE"],
    AU["groups"]["spatial"]["point"]["conf_ens"]["CE"], AU["groups"]["spatial"]["point"]["db_conf_ens"]["CE"]))
def iv(c):
    return "%s to %s" % tuple(("%.3f" % x).replace("-", "$-$") for x in c)
rows.append("CE of BCC minus SC, 95\\%% interval & Spatial & %s & %s \\\\" % (
    iv(P3["verdicts"]["H4_spatial_CE"]["spatial"]), iv(AU["verdicts"]["H4_spatial_CE"]["spatial"])))
def hv(r):
    return ", ".join("pass" if r["verdicts"][h]["pass"] else "fail"
                     for h in ("H1_accuracy", "H2_plugin_IS", "H3_CE_noninferior", "H4_spatial_CE"))
rows.append("Study~2 hypotheses H1 to H4 & & %s & %s \\\\" % (hv(P3), hv(AU)))
write("tab_ablation.tex", "\n".join(rows) + "\n")
