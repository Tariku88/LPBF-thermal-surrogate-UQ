# -*- coding: utf-8 -*-
"""The journal profile: everything a journal decides, in one small JSON file kept beside the manuscript.

The house style (prose, flow, figure design, checks) does not change from journal to journal. What changes is a
set of parameters: the width of the page and of a column, the type size the journal wants in figures, word limits,
spelling, the statements it requires, its document class. Those live in the profile, and the tools read it.

    python journal_profile.py list
    python journal_profile.py new elsevier-3p journal.json      copy a bundled profile to the project
    python journal_profile.py measure main.tex [journal.json]   real text and column width of the manuscript's
                                                                   own class (compiles a three-line probe); with a
                                                                   profile, writes the widths into it
    python journal_profile.py show journal.json                 the settings for each tool, and what is still
                                                                   to confirm in the Guide for Authors
    python journal_profile.py check journal.json                unknown keys, wrong types

A bundled profile is a starting point read from a publisher's general pages. The Guide for Authors of the journal
itself decides: fill its values in, with the address and the date of the page, and clear the "confirm" list.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROFILES = HERE.parent / "assets" / "profiles"
TEXPT = 72.27                                        # TeX points to the inch; a PDF point is 1/72 inch

# The house defaults. A profile states only what its journal decides differently.
DEFAULTS = {
    "name": "House defaults (no journal chosen)",
    "publisher": "",
    "checked_on": "",
    "sources": [],
    "confirm": ["Everything: no journal is chosen yet"],
    "latex": {"class": "article", "options": "11pt,a4paper", "bibstyle": "unsrtnat",
              "skeleton": "skeleton_generic.tex"},
    "layout": {"text_width_pt": 455.24, "column_width_pt": 455.24, "columns": 1, "body_pt": 11},
    "language": {"spelling": "british",              # british | american | either
                 "first_person": False},             # the house style is impersonal whatever the journal allows
    "title": {"max_words": None, "max_chars": None},
    "abstract": {"max_words": 250, "min_words": None, "structured": False, "headings": [],
                 "no_citations": True, "no_math": False},
    "keywords": {"min": 4, "max": 6, "name": "Keywords"},
    "highlights": {"required": False, "min": 3, "max": 5, "max_chars": 85},
    "length": {"max_words": None, "max_pages": None, "max_figures": None, "max_references": None},
    "structure": {"limitations_section": False,      # True when the journal requires one
                  "contributions_list": True, "numbered_conclusions": True,
                  "section_citations": False},       # True when the journal's readers expect "Section 3"
    "captions": {"max_words": 40, "figure_ref": "Fig.", "figure_caption": "below", "table_caption": "above"},
    "figures": {"font": "Times New Roman", "font_class": "serif",   # serif | sans | either
                "size_pt": 7.0, "min_size_pt": 6.0, "sub_min_pt": 5.0,
                "panel_label": "(a)",                # "(a)" bold, or "a" bold lower case
                "panel_label_pt": None,              # a size for the panel letter alone, when the journal sets one
                "widths_mm": {},                     # the journal's own figure widths, when it names them
                "max_height_mm": None,
                "min_dpi": {"halftone": 300, "combination": 500, "line": 1000},
                "formats": ["pdf", "eps"], "no_type3": False, "min_line_pt": 0.25},
    "back_matter": [
        {"match": "credit|author contribution", "title": "Author contributions (CRediT)"},
        {"match": "competing interest|conflict of interest", "title": "Declaration of competing interest"},
        {"match": "data availab|data and code", "title": "Data availability"},
        {"match": "acknowledg|funding", "title": "Acknowledgements or funding"}],
    "ai_disclosure": {"where": "as the journal's guide says",
                      "notes": "For the reply to the user only: no AI trace goes into any file."},
    "review": {"double_blind": False, "line_numbers": False, "double_spaced": False},
    "references": {"style": "numbered in order of citation"},
}


def merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "widths_mm":
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def find(name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.is_file():
        return p
    q = PROFILES / (str(name_or_path).removesuffix(".json") + ".json")
    if q.is_file():
        return q
    raise SystemExit("no profile '%s'. Bundled: %s" % (name_or_path, ", ".join(sorted(x.stem for x in PROFILES.glob("*.json")))))


def load(name_or_path: str) -> dict:
    """The profile merged over the house defaults. Used by audit_manuscript, check_figures and paperfig."""
    p = find(name_or_path)
    prof = merge(DEFAULTS, json.loads(p.read_text(encoding="utf-8")))
    prof["_file"] = str(p)
    return prof


def width_pt(prof: dict, span: str = "text") -> tuple[float, float]:
    """(TeX points, PDF points) of a figure across the text block ('text'), one column ('column'), or one of the
    journal's named figure widths ('single', 'one_and_half', 'double', ...)."""
    lay, named = prof["layout"], prof["figures"].get("widths_mm") or {}
    if span in ("text", "column"):
        v = lay["text_width_pt"] if span == "text" else (lay["column_width_pt"] or lay["text_width_pt"])
        if not v:
            raise SystemExit("the %s width of this journal's page is not in the profile yet. Measure it from the "
                             "manuscript:\n  journal_profile.py measure main.tex %s\nor name one of the journal's "
                             "figure widths: --span %s" % (span, prof.get("_file", "journal.json"),
                                                           " | ".join(sorted(named)) or "(none listed)"))
        tex = float(v)
    elif span in named:
        tex = float(named[span]) / 25.4 * TEXPT
    else:
        raise SystemExit("span '%s' is not 'text', 'column' or one of %s" % (span, sorted(named)))
    return tex, tex * 72.0 / TEXPT


def measure(tex_file: str) -> dict:
    """Text width, column width, number of columns and body size of the manuscript's own class and preamble."""
    src_path = Path(tex_file).resolve()
    src = src_path.read_text(encoding="utf-8", errors="replace")
    i = src.find("\\begin{document}")
    if i < 0:
        raise SystemExit("no \\begin{document} in %s" % tex_file)
    probe = (src[:i] + "\n\\begin{document}\n\\makeatletter\n"
             "\\typeout{PFW text=\\the\\textwidth\\space col=\\the\\columnwidth\\space "
             "cols=\\if@twocolumn 2\\else 1\\fi\\space body=\\f@size}\n\\makeatother\nx\n\\end{document}\n")
    if not shutil.which("pdflatex"):
        raise SystemExit("pdflatex is not on the path")
    tmp = Path(tempfile.mkdtemp(prefix="pfprobe_"))
    try:
        (tmp / "pfprobe.tex").write_text(probe, encoding="utf-8")
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-output-directory", str(tmp),
                            str(tmp / "pfprobe.tex")], cwd=str(src_path.parent), capture_output=True, text=True,
                           errors="replace", timeout=300)
        m = re.search(r"PFW text=([\d.]+)pt col=([\d.]+)pt cols=(\d) body=([\d.]+)", r.stdout)
        if not m:
            raise SystemExit("the probe did not compile. Last lines of the log:\n" + r.stdout[-600:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    t, c, n, b = float(m.group(1)), float(m.group(2)), int(m.group(3)), float(m.group(4))
    return {"text_width_pt": round(t, 2), "column_width_pt": round(c, 2), "columns": n, "body_pt": b}


def fmt_w(tex: float) -> str:
    return "%.2f TeX pt = %.2f PDF pt = %.1f mm" % (tex, tex * 72 / TEXPT, tex * 25.4 / TEXPT)


def show(prof: dict) -> None:
    lay, fig = prof["layout"], prof["figures"]
    print("Journal profile: %s" % prof["name"])
    print("  file          %s" % prof.get("_file", ""))
    if prof.get("checked_on"):
        print("  read on       %s" % prof["checked_on"])
    for s in prof.get("sources", []):
        print("  source        %s" % s)
    print("\nPage")
    print("  class         \\documentclass[%s]{%s}, bibliography style %s"
          % (prof["latex"]["options"], prof["latex"]["class"], prof["latex"]["bibstyle"]))
    measured = bool(lay["text_width_pt"])
    if measured:
        print("  text width    " + fmt_w(lay["text_width_pt"]))
        if lay["columns"] > 1:
            print("  column width  " + fmt_w(lay["column_width_pt"]))
    else:
        print("  text width    NOT MEASURED: journal_profile.py measure main.tex %s" % prof.get("_file", "journal.json"))
    for k, mm in (fig.get("widths_mm") or {}).items():
        print("  figure '%s'   %.0f mm = %.1f PDF pt (the journal's own figure width)" % (k, mm, mm / 25.4 * 72))
    print("\nText")
    ab = prof["abstract"]
    print("  spelling      %s; first person %s" % (prof["language"]["spelling"],
                                                   "allowed" if prof["language"]["first_person"] else "not used"))
    print("  abstract      at most %s words%s" % (ab["max_words"], "; structured: " + ", ".join(ab["headings"])
                                                   if ab["structured"] else ""))
    print("  keywords      %s to %s (%s)" % (prof["keywords"]["min"], prof["keywords"]["max"], prof["keywords"]["name"]))
    hl = prof["highlights"]
    print("  highlights    " + ("%d to %d lines of at most %d characters" % (hl["min"], hl["max"], hl["max_chars"])
                                 if hl["required"] else "none"))
    print("  captions      at most %s words; figures cited as '%s'" % (prof["captions"]["max_words"],
                                                                         prof["captions"]["figure_ref"]))
    print("\nFigures")
    print("  lettering     %s, %.1f pt as printed, nothing below %.1f pt (subscripts %.1f pt)"
          % (fig["font"], fig["size_pt"], fig["min_size_pt"], fig["sub_min_pt"]))
    print("  panel labels  %s in bold%s" % (fig["panel_label"], ", %g pt" % fig["panel_label_pt"]
                                             if fig.get("panel_label_pt") else ""))
    d = fig["min_dpi"]
    print("  resolution    photographs %s dpi, combination %s dpi, line art %s dpi; formats %s"
          % (d["halftone"], d["combination"], d["line"], ", ".join(fig["formats"])))
    print("\nSettings for the tools")
    spans = (["text"] + (["column"] if lay["columns"] > 1 else [])) if measured else list(fig.get("widths_mm") or {})
    label = {"text": "text block", "column": "column"}
    for span in spans:
        tex, pdf = width_pt(prof, span)
        cm = pdf / 72 * 2.54
        print("  figure across the %s (%.1f cm):" % (label.get(span, "journal's '%s' width" % span), cm))
        print("    MATLAB   %spf_export(fig, file, %.1f, <height cm>, 'SizePt', %g, 'PrintWidthPt', %.2f%s)"
              % ("" if fig["font"] == "Times New Roman" else "pf_font('%s'); " % fig["font"],
                 cm / 0.9556, fig["size_pt"], pdf,
                 ("" if fig["panel_label"] == "(a)" else ", 'PanelStyle', '%s'" % fig["panel_label"])
                 + (", 'PanelSizePt', %g" % fig["panel_label_pt"] if fig.get("panel_label_pt") else "")))
        print("    Python   pf.PaperFig.from_profile(r'%s', H=<units>, span='%s')" % (prof.get("_file", "journal.json"), span))
        print("    check    check_figures.py --profile %s --span %s figs/" % (prof.get("_file", "journal.json"), span))
    print("  all figures of the manuscript, each at its own width:")
    print("    check    check_figures.py --profile %s --tex main.tex" % prof.get("_file", "journal.json"))
    print("  audit      audit_manuscript.py main.tex --profile %s" % prof.get("_file", "journal.json"))
    print("\nStatements the journal expects")
    for b in prof["back_matter"]:
        ai = re.search(r"generative ai|artificial intelligence|ai-assisted|\bai\b", b["match"])
        print("  - " + b["title"] + ("  (the authors' own statement; never written by the assistant)" if ai else ""))
    print("  AI disclosure, to tell the user once in the reply (no AI trace in any file):")
    print("    %s. %s" % (prof["ai_disclosure"]["where"], prof["ai_disclosure"].get("notes", "")))
    if prof.get("confirm"):
        print("\nTo confirm in the Guide for Authors of the journal itself")
        for c in prof["confirm"]:
            print("  ? " + c)


def check(prof_path: str) -> int:
    raw = json.loads(find(prof_path).read_text(encoding="utf-8"))
    bad = []

    def walk(d, ref, path):
        for k, v in d.items():
            if k.startswith("_") or path + k in ("figures.widths_mm",):
                continue
            if k not in ref:
                bad.append("unknown key '%s%s'" % (path, k))
            elif isinstance(ref[k], dict) and isinstance(v, dict):
                walk(v, ref[k], path + k + ".")
            elif ref[k] is not None and v is not None and not isinstance(v, (type(ref[k]), int, float) if
                                                                           isinstance(ref[k], (int, float)) else type(ref[k])):
                bad.append("'%s%s' should be %s" % (path, k, type(ref[k]).__name__))
    walk(raw, DEFAULTS, "")
    prof = merge(DEFAULTS, raw)
    if prof["language"]["spelling"] not in ("british", "american", "either"):
        bad.append("language.spelling is british, american or either")
    if prof["figures"]["size_pt"] < prof["figures"]["min_size_pt"]:
        bad.append("figures.size_pt is below figures.min_size_pt")
    tw, cw = prof["layout"]["text_width_pt"], prof["layout"]["column_width_pt"]
    if tw and cw and cw > tw + 0.01:
        bad.append("layout.column_width_pt is wider than the text")
    if not tw:
        print("  note: layout.text_width_pt is empty; run 'measure' on the manuscript")
    for b in bad:
        print("  - " + b)
    print("%s: %s" % (prof_path, "valid" if not bad else "%d problem(s)" % len(bad)))
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p = sub.add_parser("new")
    p.add_argument("base")
    p.add_argument("out")
    p = sub.add_parser("measure")
    p.add_argument("tex")
    p.add_argument("profile", nargs="?")
    p = sub.add_parser("show")
    p.add_argument("profile")
    p = sub.add_parser("check")
    p.add_argument("profile")
    a = ap.parse_args()

    if a.cmd == "list":
        for f in sorted(PROFILES.glob("*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            print("%-24s %s" % (f.stem, d.get("name", "")))
        return 0
    if a.cmd == "new":
        out = Path(a.out)
        if out.exists():
            raise SystemExit("%s exists; not overwritten" % out)
        shutil.copyfile(find(a.base), out)
        print("wrote %s from '%s'. Fill in the journal's own values, then: journal_profile.py show %s" % (out, a.base, out))
        return 0
    if a.cmd == "measure":
        m = measure(a.tex)
        print("text width    " + fmt_w(m["text_width_pt"]))
        print("column width  " + fmt_w(m["column_width_pt"]))
        print("columns %d, body %g pt" % (m["columns"], m["body_pt"]))
        if a.profile:
            p = Path(a.profile)
            d = json.loads(p.read_text(encoding="utf-8"))
            d.setdefault("layout", {}).update(m)
            p.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print("written into %s" % p)
        return 0
    if a.cmd == "show":
        show(load(a.profile))
        return 0
    return check(a.profile)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.exit(main())
