# -*- coding: utf-8 -*-
"""paperfig: flowcharts, framework drawings and labelled photographs in the manuscript style.

A thin layer over figlib (same folder). figlib gives the shapes, the anchors on their borders, the right-angle
connectors and the layout check. This layer fixes what the manuscript style asks for, so that a drawing starts in
that style instead of being restyled afterwards:

  - ONE type size for every text of the figure, chosen as it will be PRINTED (7 pt by default);
  - black outlines; white blocks; three fills only, each with one meaning (MODEL, KEYQ, RESULT);
  - blocks sized from their text, with room to spare, and one height along a row;
  - clusters: a dashed grey frame with a small bold name on its top left corner, no number;
  - a decision diamond and a start/end terminal for procedure flowcharts;
  - photographs side by side at one height, with labels outside the pictures.

Coordinates are those of figlib: x to the right, y DOWN, one unit = 0.01 inch = 0.72 pt.

    import paperfig as pf
    f = pf.PaperFig.from_profile("journal.json", H=150)      # width, type size and font of the journal
    f = pf.PaperFig(H=150, linewidth_pt=468, print_pt=7)     # or the same by hand
    a, b, c = f.row(60, 20, ["Acquisition", ("Fitted\nmodel", "model"), ("Estimate", "result")])
    f.cluster("Estimation", [a, b, c])
    f.save("fig_flow.png")                                    # lint report, fig_flow.png and fig_flow.pdf

Include the PDF with \\includegraphics[width=\\linewidth]{fig_flow.pdf}. The canvas is as wide as the text block,
so the lettering prints at print_pt.
"""
import math
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figlib as fl                                  # noqa: E402
from figlib import Fig, Node                         # noqa: E402
from matplotlib.lines import Line2D                  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon   # noqa: E402
from PIL import Image                                # noqa: E402
from matplotlib import rcParams                      # noqa: E402

# TrueType outlines in the PDF instead of matplotlib's default Type 3 glyphs: the look is the same, and the file
# passes a publisher's font check that refuses Type 3 (IEEE PDF eXpress does).
rcParams["pdf.fonttype"] = 42

BLACK = "#000000"
# (fill, outline). A fill marks a role; every other block is white.
PLAIN = ("#FFFFFF", BLACK)          # an ordinary step, a stored item, an input
MODEL = (fl.BLUE[0], BLACK)         # the learned or fitted model, or the proposed step
KEYQ = (fl.KEY[0], BLACK)           # the key quantity: at most one per figure, white bold text
RESULT = (fl.YELLOW[0], BLACK)      # the result
ROLES = {"plain": PLAIN, "model": MODEL, "key": KEYQ, "result": RESULT}
FRAME = "#7F7F7F"                   # dashed frame of a cluster: grey, so it is not read as a dashed arrow
PT_PER_UNIT = 0.72
SANS_NAMES = ("arial", "helvet", "calibri", "verdana", "tahoma", "segoe", "dejavu sans", "liberation sans", "myriad")


def set_font(name="Times New Roman"):
    """The typeface of every drawing made after this call. The house default is Times New Roman; a journal that
    asks for a sans-serif face in figures (the Nature journals, many Springer journals) gets it from its profile."""
    if any(k in name.lower() for k in SANS_NAMES):
        rcParams["font.family"] = "sans-serif"
        rcParams["font.sans-serif"] = [name, "Arial", "Helvetica", "DejaVu Sans"]
        rcParams["mathtext.fontset"] = "custom"
        rcParams["mathtext.rm"], rcParams["mathtext.it"], rcParams["mathtext.bf"] = name, name + ":italic", name + ":bold"
    else:
        rcParams["font.family"] = "serif"
        rcParams["font.serif"] = [name, "Times New Roman", "STIXGeneral", "DejaVu Serif"]
        rcParams["mathtext.fontset"] = "stix"


def photos_height(paths, linewidth_pt=468.0, crops=None, gap=14.0, margin=4.0):
    """Height, in units, of photographs placed side by side across the printed width by photos_row(). Call it first
    to choose the height of the canvas: H = band above + this height + band below. linewidth_pt: the printed width
    (journal_profile.width_pt(profile, span)[1] when a profile is used)."""
    crops = crops or [None] * len(paths)
    W = int(math.floor(linewidth_pt / 72.0 * 100.0))
    return (W - 2 * margin - gap * (len(paths) - 1)) / sum(_aspects(paths, crops))


def _aspects(paths, crops):
    out = []
    for p, c in zip(paths, crops):
        w0, h0 = Image.open(p).size
        if c:
            w0, h0 = w0 * (c[2] - c[0]), h0 * (c[3] - c[1])
        out.append(w0 / float(h0))
    return out


class Diamond(Node):
    """Decision of a procedure flowchart. The four anchors are its four corners."""
    kind = "diamond"

    def outline(self):
        return [(self.cx, self.y), (self.x2, self.cy), (self.cx, self.y2), (self.x, self.cy)]

    def l(self, f=0.5, at=None):
        return (self.x, self.cy)

    def r(self, f=0.5, at=None):
        return (self.x2, self.cy)

    def t(self, f=0.5, at=None):
        return (self.cx, self.y)

    def b(self, f=0.5, at=None):
        return (self.cx, self.y2)


class PaperFig(Fig):
    """A figure as wide as the text block (linewidth_pt), whose every text prints at print_pt."""

    def __init__(self, H, linewidth_pt=468.0, print_pt=7.0, dpi=600, font=None, min_print_pt=None):
        """linewidth_pt: the width at which the figure is printed (the text block, or one column). print_pt: the one
        type size, as printed. font: a typeface other than Times New Roman, when the journal asks for one."""
        if font:
            set_font(font)
        W = int(math.floor(linewidth_pt / 72.0 * 100.0))
        scale = (W * PT_PER_UNIT) / float(linewidth_pt)          # 1.0 up to the rounding of W
        size = print_pt * scale                                  # drawn size that prints at print_pt
        floor = min(print_pt, 6.0) if min_print_pt is None else min(print_pt, min_print_pt)
        Fig.__init__(self, W, H, dpi=dpi, fs_scale=size / fl.FS_LABEL, lw_scale=0.56, head_scale=0.75,
                     min_pt=floor * scale, pdf=True)
        self.size, self.print_pt, self.linewidth_pt = size, float(print_pt), float(linewidth_pt)

    @classmethod
    def from_profile(cls, profile, H, span="text", dpi=600):
        """A canvas for the journal of `profile` (a file made with journal_profile.py, or the name of a bundled
        one). span: 'text' for the width of the text block, 'column' for one column of a two-column page, or one of
        the figure widths the journal names ('single', 'double', ...). Width, type size and typeface come from the
        profile; everything else is the house style."""
        import journal_profile as jp
        prof = jp.load(profile) if isinstance(profile, (str, os.PathLike)) else profile
        fig = prof["figures"]
        f = cls(H, linewidth_pt=jp.width_pt(prof, span)[1], print_pt=fig["size_pt"], dpi=dpi, font=fig["font"],
                min_print_pt=fig["min_size_pt"])
        f.span, f.profile = span, prof
        return f

    # ------------------------------------------------------------------ text: one size
    def text(self, x, y, s, fs=None, **kw):
        """Every text of the figure has the same size; fs is accepted and ignored."""
        return Fig.text(self, x, y, s, fs=fl.FS_LABEL, **kw)

    def caption(self, x, y, s, ha="center", italic=True, color=fl.CAPTION, **_ignored):
        """Small grey note; y is the centre of its first line. italic: a comment, a condition, the name of a flow.
        italic=False: the plain name of what the block beside it holds."""
        pitch = 1.10 * self.size / PT_PER_UNIT
        for i, line in enumerate(s.split("\n")):
            self.text(x, y + i * pitch, line, color=color, italic=italic, ha=ha)

    def signal(self, a, b, s, at=0.5, gap=None, fs=None):
        """Name of the quantity carried by the segment a -> b: above a horizontal segment, right of a vertical one."""
        (ax_, ay), (bx, by) = a, b
        gap = 1.29 * self.size if gap is None else gap
        if abs(ay - by) <= abs(ax_ - bx):
            return self.text(ax_ + at * (bx - ax_), ay - gap, s)
        return self.text(ax_ + 6.0, ay + at * (by - ay), s, ha="left")

    def measure(self, s, bold=False):
        """Width and height of the text s in units, at the size of the figure."""
        t = self.ax.text(0, 0, s, fontsize=self.size, fontweight="bold" if bold else "normal",
                         linespacing=self.linespacing, ha="left", va="top")
        bb = t.get_window_extent(self.fig.canvas.get_renderer())
        t.remove()
        px = self.dpi * self.unit
        return bb.width / px, bb.height / px

    # ------------------------------------------------------------------ blocks
    def box(self, x, y, w, h, text="", style=PLAIN, **kw):
        """A block with explicit size; (x, y) is its top left corner. Default: white with a black outline."""
        return Fig.box(self, x, y, w, h, text, style=style, **kw)

    def size_of(self, text, bold=False, pad=(9.0, 7.0), min_w=30.0, min_h=24.0):
        """Size of a block that holds `text` with room to spare."""
        tw, th = self.measure(text, bold)
        return max(math.ceil(tw + 2 * pad[0]), min_w), max(math.ceil(th + 2 * pad[1]), min_h)

    def block(self, x, Y, text, role="plain", w=None, h=None, dashed=False, cx=None, pad=(9.0, 7.0)):
        """A step sized from its text, centred on the row axis Y; x is its left edge (or give cx, its centre).
        role: 'plain', 'model', 'key' or 'result'. dashed=True: an input or a store that is not a step."""
        bold = role == "key"
        bw, bh = self.size_of(text, bold, pad)
        w, h = (w or bw), (h or bh)
        if cx is not None:
            x = cx - w / 2.0
        return self.box(x, Y - h / 2.0, w, h, text, style=ROLES[role], dashed=dashed, bold=bold,
                        color="white" if role == "key" else fl.INK)

    def row(self, Y, x, items, gap=30.0, h=None, arrows=True):
        """Blocks from left to right on the axis Y, all of one height (the tallest, or h), joined by arrows.
        items: a text, or (text, role), or (text, role, {keyword arguments of block}). Returns the blocks."""
        spec = []
        for it in items:
            if isinstance(it, str):
                it = (it,)
            text, role = it[0], (it[1] if len(it) > 1 else "plain")
            kw = dict(it[2]) if len(it) > 2 else {}
            spec.append((text, role, kw))
        if h is None:
            h = max(self.size_of(t, r == "key")[1] for t, r, _ in spec)
        out = []
        for text, role, kw in spec:
            n = self.block(x, Y, text, role, h=kw.pop("h", h), **kw)
            if out and arrows:
                self.link(out[-1].r(), n.l(at=Y), "h")
            out.append(n)
            x = n.x2 + gap
        return out

    def terminal(self, x, Y, text, cx=None):
        """Start or end of a procedure: a block with fully rounded ends."""
        tw, th = self.measure(text)
        h = max(math.ceil(th + 12.0), 22.0)
        w = math.ceil(tw + h + 6.0)
        if cx is not None:
            x = cx - w / 2.0
        return self.box(x, Y - h / 2.0, w, h, text, style=PLAIN, radius=h / 2.0)

    def decision(self, cx, cy, text, w=None, h=None):
        """A decision: a white diamond with a black outline, centred on (cx, cy). Keep the question to one or two
        words and write the outcomes beside the exits with caption()."""
        tw, th = self.measure(text)
        w = w or math.ceil(2.0 * tw + 16.0)
        h = h or math.ceil(2.0 * th + 16.0)
        n = Diamond(cx - w / 2.0, cy - h / 2.0, w, h)
        n.style = PLAIN
        self.ax.add_patch(Polygon(n.outline(), closed=True, fc=PLAIN[0], ec=PLAIN[1], lw=0.9 * self.lw_scale,
                                  zorder=3, joinstyle="miter"))
        self._register(n, text)
        self.text(cx, cy, text, z=4, owner=n)
        return n

    def cluster(self, name, nodes=None, frame=None, pad=(10.0, 22.0, 10.0, 12.0), tint=None):
        """Dashed grey frame around the blocks of one part, with its name in bold on the top left corner, no number.
        nodes: the blocks to enclose, with pad = (left, top, right, bottom); or frame = (x, y, w, h). Draw it after
        its content. Leave 22 units above the blocks when notes sit over them, 12 otherwise.
        tint: optional pale fill behind the part (one per part, much lighter than any block fill, taken from the
        colour of the method family the part holds in the data figures); the blocks stay white on it."""
        if frame is None:
            x0 = min(n.x for n in nodes) - pad[0]
            y0 = min(n.y for n in nodes) - pad[1]
            x1 = max(n.x2 for n in nodes) + pad[2]
            y1 = max(n.y2 for n in nodes) + pad[3]
        else:
            x0, y0, x1, y1 = frame[0], frame[1], frame[0] + frame[2], frame[1] + frame[3]
        n = self.container(x0, y0, x1 - x0, y1 - y0, color=FRAME)
        if tint is not None:                         # behind the blocks and the frame; not a block, so not linted
            self.ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=7",
                                             fc=tint, ec="none", lw=0, zorder=0.5))
        self.text(x0 + 2.0, y0 - 4.0, name, bold=True, ha="left", va="baseline")
        return n

    def legend_key(self, x, y, text, dashed=True, length=24.0):
        """The meaning of a line style, said once: a short sample at (x, y) and an italic note to its right."""
        self.ax.add_line(Line2D([x, x + length], [y, y], color=fl.INK, lw=self.lw,
                                ls=(0, (4, 2.5)) if dashed else "-", dash_capstyle="butt", zorder=5))
        pitch = 1.10 * self.size / PT_PER_UNIT
        self.caption(x + length + 6.0, y - (text.count("\n")) * pitch / 2.0, text, ha="left")

    # ------------------------------------------------------------------ photographs
    def photos_row(self, paths, top, crops=None, gap=14.0, margin=4.0, border=FRAME):
        """Photographs side by side at ONE height, filling the width. crops: one (left, top, right, bottom) in
        fractions per picture, or None. Returns the pictures; label their parts with callout() and photo_xy(),
        the labels above and below (vertical leaders) or at the outer side (horizontal leaders): label_part().
        The height of the pictures follows from their shapes: get it from photos_height() before choosing the
        canvas height."""
        crops = crops or [None] * len(paths)
        ars = _aspects(paths, crops)
        h = (self.W - 2 * margin - gap * (len(paths) - 1)) / sum(ars)
        out, x = [], margin
        for p, c, ar in zip(paths, crops, ars):
            out.append(self.image(p, x=x, y=top, w=h * ar, crop=c, border=border, see_through=True))
            x += h * ar + gap
        return out

    @staticmethod
    def part_xy(pic, fx, fy):
        """Canvas coordinates of a point of a picture, given as fractions of the picture AS SHOWN (after its crop),
        from its top left corner. (figlib's photo_xy takes pixels of the original file instead.)"""
        return (pic.x + fx * pic.w, pic.y + fy * pic.h)

    def label_part(self, pic, fx, fy, text, side="top", band=14.0):
        """Name a part of a photograph from OUTSIDE the picture: the text in the band above ('top') or below
        ('bottom') the picture, or beside it ('left', 'right'), a thin straight leader, and a dot on the part.
        (fx, fy): the part, in fractions of the picture as shown. band: distance of the text from the picture."""
        x, y = self.part_xy(pic, fx, fy)
        half = 0.62 * (self.size / PT_PER_UNIT) * (1 + text.count("\n")) + 1.5
        if side == "top":
            ty = pic.y - band
            return self.callout(text, (x, ty), [(x, ty + half), (x, y)], ha="center", va="center")
        if side == "bottom":
            ty = pic.y2 + band
            return self.callout(text, (x, ty), [(x, ty - half), (x, y)], ha="center", va="center")
        if side == "left":
            return self.callout(text, (pic.x - band, y), [(pic.x - band + 3.0, y), (x, y)], ha="right", va="center")
        if side == "right":
            return self.callout(text, (pic.x2 + band, y), [(pic.x2 + band - 3.0, y), (x, y)], ha="left", va="center")
        raise ValueError("side is 'top', 'bottom', 'left' or 'right'")

    # ------------------------------------------------------------------ checks
    def lint(self, tol=0.6, min_rel=0.011, verbose=True):
        """The checks of figlib, and those of the manuscript style: one key quantity, three role fills, black
        outlines."""
        out = Fig.lint(self, tol=tol, min_rel=min_rel, verbose=False)
        keys = [n for n in self.nodes if n.style and str(n.style[0]).lower() == KEYQ[0].lower()]
        if len(keys) > 1:
            out.append("%d key quantities (%s): a figure has at most one saturated block"
                       % (len(keys), ", ".join("'%s'" % n.label for n in keys)))
        allowed = {s[0].lower() for s in ROLES.values()} | {"none"}
        for n in self.nodes:
            if n.x < -tol or n.y < -tol or n.x2 > self.W + tol or n.y2 > self.H + tol:
                out.append("'%s' leaves the canvas (%.0f x %.0f units): it spans x %.0f to %.0f, y %.0f to %.0f"
                           % (n.label or n.kind, self.W, self.H, n.x, n.x2, n.y, n.y2))
        for n in self.nodes:
            if not n.style:
                continue
            if str(n.style[0]).lower() not in allowed:
                out.append("block '%s' has a fill outside the three role fills (model, key quantity, result)"
                           % n.label)
            if not n.container and str(n.style[1]).lower() != BLACK:
                out.append("block '%s' has an outline that is not black" % n.label)
        if verbose:
            if out:
                print("paperfig lint: %d problem(s)" % len(out))
                for w in out:
                    print("  - " + w)
            else:
                print("paperfig lint: clean (%d shapes, %d connectors, %d arrow tips). Type %.2f pt drawn, %.1f pt "
                      "as printed at a width of %.1f pt. It cannot judge balance, alignment or wording: look at "
                      "the picture, the tip sheet and the zoom tiles."
                      % (len(self.nodes), len(self.paths), len(self.tips), self.size, self.print_pt,
                         self.linewidth_pt))
        return out
