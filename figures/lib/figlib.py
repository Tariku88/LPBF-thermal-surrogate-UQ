# -*- coding: utf-8 -*-
"""figlib: block diagrams in the style of a figure from a robotics journal paper (matplotlib, no other dependency
than numpy and Pillow).

Additions: callout() and photo_xy() to label parts of a photograph,
image(see_through=True); fanout() for one source feeding several blocks; stack() returns the
front shape with .back, the rearmost copy, so a connector can leave the stack without cutting the copies; raw
docstring of Fig.paper (no SyntaxWarning).

Look: white canvas, pastel shapes with thin dark outlines, trapezoid encoders, serif labels, STIX mathematics, thin
black connectors routed at right angles, small solid arrowheads.

The idea that makes the figures clean: a connector is never drawn from typed coordinates of "about where the box is".
Every shape returns a Node with anchor points ON its border (l, r, t, b), and connectors are built from these anchors.
The arrowhead is a filled triangle whose tip is exactly the anchor, and the line stops inside the head, so an arrow can
neither float in front of a box nor poke into it. Fig.lint() then checks the whole figure: arrow tips and connector
ends attached to a border or to another line, no line through a shape or a label, no text outside its box, no
overlapping labels, readable font sizes, one key box, no sentence in a box, black connectors, unstretched pictures.

Vertical reference of each call (y points down): box, trap and image take the TOP edge; text and caption take the
CENTRE of the (first) line; title takes the BASELINE. A block of height h centred on the row axis Y is
box(x, Y - h / 2, w, h).

Coordinates: x to the right, y DOWN, one unit = 0.01 inch. A 1000 x 450 canvas is 10 x 4.5 inches, so font sizes are
true points when the figure is placed 10 inches wide (the full width of a 4:3 slide).

    from figlib import Fig, BLUE, LBLUE, KEY
    f = Fig(1000, 300)
    a = f.box(40, 100, 120, 40, "Estimator", style=LBLUE)
    b = f.box(240, 100, 90, 40, "$\\hat{\\mathbf{z}}_t$", style=KEY, color="white", bold=True, fs=13)
    f.link(a.r(), b.l(), "h")
    f.save("fig.png")            # prints the lint report; f.tip_sheet("fig.png") shows every arrow tip enlarged
"""
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Rectangle
from matplotlib.lines import Line2D
from matplotlib import rcParams
from PIL import Image, ImageDraw, ImageFont

rcParams["font.family"] = "serif"
rcParams["font.serif"] = ["Times New Roman", "STIXGeneral", "DejaVu Serif"]
rcParams["mathtext.fontset"] = "stix"

# Palette (fill, outline). Each color has ONE meaning, the same in every figure of a document.
BLUE = ("#BDD7EE", "#41719C")      # learned module, policy, controller
ORANGE = ("#F8CBAD", "#C55A11")    # encoder of sensor 1
GREEN = ("#C5E0B4", "#548235")     # encoder of sensor 2
YELLOW = ("#FFE699", "#BF9000")    # prediction, output, operator
GRAY = ("#E7E6E6", "#7F7F7F")      # fixed physics, hardware, anything not learned
LBLUE = ("#DAE3F3", "#8FAADC")     # processing block (filter, fusion, memory)
LGREEN = ("#E2F0D9", "#93C47D")    # safety check, loss, identification
LRED = ("#F8D7DA", "#C0504D")      # disagreement, surprise, alarm
KEY = ("#2E75B6", "#1F4E79")       # THE key state of the figure: one saturated box, white bold text
WHITE = ("#FFFFFF", "#7F7F7F")     # candidates, external inputs (often dashed)
# Second convention, for a proposal figure whose message is "what I add to what exists" (no grey, no orange there):
EXISTING = ("#FFFFFF", "#000000")  # component that exists already: white fill, black outline
NEW = ("#FFFFFF", "#1F5FA8")       # proposed component: white fill, blue outline
INK = "#000000"
CAPTION = "#404040"                # small italic captions

# Font sizes in points for a figure about 10 inches wide (scale them with the width)
FS_TITLE, FS_LABEL, FS_CAPTION, FS_KEY = 11.5, 9.8, 8.8, 12.5

# Figure widths in inches for a paper: the figure is drawn at its printed size and included without scaling, so that
# its lettering has the size of the caption. Use Fig.paper("ieee-col", H) or Fig.paper(5.5, H) for another class.
PAPER_WIDTHS = {"ieee-col": 3.487, "ieee-text": 7.14, "single": 6.5, "elsevier-col": 3.54, "elsevier-text": 7.48,
                "springer-text": 4.80}


# ---------------------------------------------------------------------------------------------- small geometry
def _dist_point_seg(p, a, b):
    px, py = p
    ax_, ay = a
    bx, by = b
    dx, dy = bx - ax_, by - ay
    L2 = dx * dx + dy * dy
    if L2 == 0:
        return math.hypot(px - ax_, py - ay)
    t = max(0.0, min(1.0, ((px - ax_) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax_ + t * dx), py - (ay + t * dy))


def _inside_poly(p, poly):
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def _clip_len(a, b, x0, y0, x1, y1):
    """Length of the part of segment a-b that lies inside the rectangle (Liang-Barsky)."""
    if x1 <= x0 or y1 <= y0:
        return 0.0
    dx, dy = b[0] - a[0], b[1] - a[1]
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, a[0] - x0), (dx, x1 - a[0]), (-dy, a[1] - y0), (dy, y1 - a[1])):
        if p == 0:
            if q < 0:
                return 0.0
        else:
            t = q / p
            if p < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
    return max(0.0, t1 - t0) * math.hypot(dx, dy)


def _strip_math(line):
    """A formula between dollar signs counts as one word."""
    out, inside = [], False
    for part in line.split("$"):
        out.append(" X " if inside else part)
        inside = not inside
    return "".join(out)


# ---------------------------------------------------------------------------------------------- nodes
class Node:
    """A shape on the canvas. Anchors return points on its border: by fraction along the side (f) or by absolute
    coordinate (at=...). Use at= to keep a connector straight: f.link(a.r(), b.l(at=a.cy), 'h')."""
    kind = "box"

    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h = float(x), float(y), float(w), float(h)
        self.radius = 0.0          # corner radius (rounded boxes)
        self.style = None          # (fill, outline)
        self.container = False     # a frame that only groups other shapes: lines may cross it
        self.label = ""

    def l(self, f=0.5, at=None):
        return (self.x, self.y + f * self.h if at is None else at)

    def r(self, f=0.5, at=None):
        return (self.x + self.w, self.y + f * self.h if at is None else at)

    def t(self, f=0.5, at=None):
        return (self.x + f * self.w if at is None else at, self.y)

    def b(self, f=0.5, at=None):
        return (self.x + f * self.w if at is None else at, self.y + self.h)

    @property
    def cx(self):
        return self.x + self.w / 2

    @property
    def cy(self):
        return self.y + self.h / 2

    @property
    def x2(self):
        return self.x + self.w

    @property
    def y2(self):
        return self.y + self.h

    # ---- used by Fig.lint()
    def outline(self):
        x, y, w, h = self.x, self.y, self.w, self.h
        return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]

    def border_dist(self, p):
        o = self.outline()
        return min(_dist_point_seg(p, o[i], o[(i + 1) % len(o)]) for i in range(len(o)))

    def on_border(self, p, tol=0.6):
        return self.border_dist(p) <= tol

    def strictly_inside(self, p, margin=0.6):
        return _inside_poly(p, self.outline()) and self.border_dist(p) > margin

    def covers(self, p, tol=0.6):
        return _inside_poly(p, self.outline()) or self.border_dist(p) <= tol


class Trap(Node):
    """Trapezoid whose short side faces `point` ('right', 'left', 'up', 'down'); k is the short/long ratio."""
    kind = "trap"

    def __init__(self, x, y, w, h, point="right", k=0.56):
        Node.__init__(self, x, y, w, h)
        self.point, self.k = point, k

    def poly(self):
        x, y, w, h, k = self.x, self.y, self.w, self.h, self.k
        d = (1 - k) / 2
        if self.point == "right":
            return [(x, y), (x + w, y + d * h), (x + w, y + h - d * h), (x, y + h)]
        if self.point == "left":
            return [(x, y + d * h), (x + w, y), (x + w, y + h), (x, y + h - d * h)]
        if self.point == "up":
            return [(x + d * w, y), (x + w - d * w, y), (x + w, y + h), (x, y + h)]
        return [(x, y), (x + w, y), (x + w - d * w, y + h), (x + d * w, y + h)]

    def outline(self):
        return self.poly()

    def _side(self, name, f, at):
        p = self.poly()
        seg = {"t": (p[0], p[1]), "r": (p[1], p[2]), "b": (p[3], p[2]), "l": (p[0], p[3])}[name]
        (x0, y0), (x1, y1) = seg
        if at is not None:
            if name in ("t", "b"):
                f = (at - x0) / (x1 - x0)
            else:
                f = (at - y0) / (y1 - y0)
        return (x0 + f * (x1 - x0), y0 + f * (y1 - y0))

    def l(self, f=0.5, at=None):
        return self._side("l", f, at)

    def r(self, f=0.5, at=None):
        return self._side("r", f, at)

    def t(self, f=0.5, at=None):
        return self._side("t", f, at)

    def b(self, f=0.5, at=None):
        return self._side("b", f, at)


class Disc(Node):
    """Circle (summing junction, graph node). l, r, t, b are the four points of the circle on the axes."""
    kind = "circle"

    def __init__(self, cx, cy, r):
        Node.__init__(self, cx - r, cy - r, 2 * r, 2 * r)
        self.rad = float(r)

    def border_dist(self, p):
        return abs(math.hypot(p[0] - self.cx, p[1] - self.cy) - self.rad)

    def strictly_inside(self, p, margin=0.6):
        return math.hypot(p[0] - self.cx, p[1] - self.cy) < self.rad - margin

    def covers(self, p, tol=0.6):
        return math.hypot(p[0] - self.cx, p[1] - self.cy) <= self.rad + tol


# ---------------------------------------------------------------------------------------------- figure
class Fig:
    def __init__(self, W, H, dpi=300, unit=0.01, fs_scale=1.0, lw_scale=1.0, head_scale=1.0, min_pt=None, pdf=False):
        """fs_scale, lw_scale and head_scale multiply every font size, line width and arrow head; min_pt, when
        given, is the smallest font size the lint accepts (in points, instead of a share of the width); pdf=True makes
        save() write a vector PDF next to the PNG. All defaults reproduce the slide look; Fig.paper() sets them for a
        figure printed at column or text width."""
        self.W, self.H, self.dpi, self.unit = W, H, dpi, unit
        self.fs_scale, self.lw_scale, self.min_pt, self.pdf = fs_scale, lw_scale, min_pt, pdf
        self.fig = plt.figure(figsize=(W * unit, H * unit), dpi=dpi)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(H, 0)
        self.ax.axis("off")
        self.lw = 0.9 * lw_scale           # line width in points
        self.head = (8.0 * head_scale, 5.2 * head_scale)   # arrow head length and width in units
        # registries used by lint() and tip_sheet()
        self.nodes, self.texts, self.segs, self.tips, self.paths = [], [], [], [], []
        self.markers = []                  # end points of callouts: a dot on a part of a photograph
        self._ghost = False                # True while stack() draws the copies behind the front shape
        self.linespacing = 1.12            # raise to about 1.3 when line 2 of a label starts with a hat or a bar
        self.saved = None

    @classmethod
    def paper(cls, width="ieee-text", H=220, body_pt=10.0, dpi=600):
        r"""A figure at its printed size. width: a key of PAPER_WIDTHS or a width in inches; H: height in units of
        0.01 inch; body_pt: the font size of the paper's body text. Labels come out at 0.8 x body_pt (8 pt in a 10 pt
        paper, the size of an IEEE caption), outlines and arrows at 0.5 pt, heads at 6 x 4 units, and the lint
        refuses anything under 6 pt. Include the PDF with \includegraphics{...} and no width option."""
        inches = PAPER_WIDTHS[width] if isinstance(width, str) else float(width)
        return cls(int(math.floor(inches * 100)), H, dpi=dpi, fs_scale=0.8 * body_pt / FS_LABEL, lw_scale=0.56,
                   head_scale=0.75, min_pt=6.0, pdf=True)

    def _register(self, n, label=""):
        n.label = (label or "").replace("\n", " ")[:40]
        if not self._ghost:
            self.nodes.append(n)
        return n

    # ------------------------------------------------------------------ shapes
    def box(self, x, y, w, h, text="", style=WHITE, fs=FS_LABEL, bold=False, color=INK, radius=5, lw=0.9, z=3,
            italic=False, dashed=False, va="center", linespacing=None):
        """Rounded rectangle; (x, y) is its top-left corner. style = (fill, outline); fill 'none' makes a frame that
        only groups other shapes. dashed=True with style=WHITE draws an input that is not a module (candidates)."""
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=%g" % radius, fc=style[0], ec=style[1],
                           lw=lw * self.lw_scale, zorder=z, ls="--" if dashed else "-", joinstyle="round")
        self.ax.add_patch(p)
        n = Node(x, y, w, h)
        n.radius = radius
        n.style = style
        n.container = str(style[0]).lower() == "none"
        self._register(n, text)
        if text:
            ty = n.cy if va == "center" else y + 0.16 * h + fs * self.fs_scale * 0.7
            self.text(n.cx, ty, text, fs=fs, bold=bold, color=color, z=z + 1, italic=italic, owner=n,
                      linespacing=linespacing)
        return n

    def container(self, x, y, w, h, radius=7, lw=0.7, color="#7F7F7F"):
        """Dashed frame around the blocks that form one module. Draw it after its content; lines may cross it."""
        return self.box(x, y, w, h, style=("none", color), dashed=True, radius=radius, z=1, lw=lw)

    def trap(self, x, y, w, h, text="", style=BLUE, point="right", k=0.56, fs=FS_LABEL, lw=0.9, z=3, color=INK,
             linespacing=None):
        """Trapezoid: an encoder (short side towards the output) or a decoder (short side towards the input)."""
        n = Trap(x, y, w, h, point, k)
        n.style = style
        self.ax.add_patch(Polygon(n.poly(), closed=True, fc=style[0], ec=style[1], lw=lw * self.lw_scale, zorder=z,
                                  joinstyle="round"))
        self._register(n, text)
        if text:
            self.text(n.cx, n.cy, text, fs=fs, color=color, z=z + 1, owner=n, linespacing=linespacing)
        return n

    def stack(self, maker, n=3, dx=3.5, dy=-3.5):
        """Draw n offset copies (back to front) of the shape produced by maker(offset_x, offset_y, is_front): the way
        to show an ensemble of models. Returns the front shape; give the text only when is_front is True."""
        node, back = None, None
        for i in range(n - 1, -1, -1):
            self._ghost = i != 0
            try:
                node = maker(i * dx, i * dy, i == 0)
            finally:
                self._ghost = False
            if i == n - 1:
                back = node
        # The rearmost copy is registered as a frame (lines may cross it) so that a connector LEAVING the stack can
        # start on its border: front.back.r(at=y) instead of front.r(at=y), which would cut through the copies.
        if back is not None and back is not node:
            back.container = True
            back.label = "stack, rear copy"
            self.nodes.append(back)
        node.back = back if back is not None else node
        return node

    def circle(self, cx, cy, r=7.5, text="+", fs=11, style=WHITE, lw=0.9, z=4):
        """Summing junction ('+'), comparison ('-') or any small labelled circle ('C' for concatenation)."""
        lw = lw * self.lw_scale
        self.ax.add_patch(Circle((cx, cy), r, fc=style[0], ec="#000000", lw=lw, zorder=z))
        n = self._register(Disc(cx, cy, r), text)
        if text in ("+", "-"):
            self.ax.add_line(Line2D([cx - r * 0.55, cx + r * 0.55], [cy, cy], color="#000000", lw=lw, zorder=z + 1))
            if text == "+":
                self.ax.add_line(Line2D([cx, cx], [cy - r * 0.55, cy + r * 0.55], color="#000000", lw=lw, zorder=z + 1))
        elif text:
            self.text(cx, cy, text, fs=fs, z=z + 1, owner=n)
        return n

    def image(self, path, x=None, y=None, w=None, h=None, border="#7F7F7F", lw=0.7, z=2, crop=None, cy=None, x2=None,
              see_through=False):
        """Picture with a thin frame. Give w or h (the other follows the aspect ratio) or both (the picture is
        stretched, so keep the ratio of the file). crop = (left, top, right, bottom) as fractions.
        Position: (x, y) is the top-left corner; cy= centres the picture on a row axis instead of y, x2= puts its
        right edge on a margin instead of x. Give the SAME h to the input and output pictures: their captions align."""
        im = Image.open(path).convert("RGB")
        if crop:
            W0, H0 = im.size
            im = im.crop((int(crop[0] * W0), int(crop[1] * H0), int(crop[2] * W0), int(crop[3] * H0)))
        ar = im.width / im.height
        if w is None:
            w = h * ar
        if h is None:
            h = w / ar
        if x is None:
            x = x2 - w
        if y is None:
            y = cy - h / 2.0
        # In a vector PDF, interpolation="none" embeds the photograph at its own resolution instead of resampling it
        # to the figure dpi (600 dpi made a 4-inch photograph weigh several MB). The PNG keeps Lanczos resampling.
        art = self.ax.imshow(np.asarray(im), extent=[x, x + w, y + h, y], zorder=z, interpolation="lanczos",
                             aspect="auto")
        self._images = getattr(self, "_images", []) + [art]
        if border:
            self.ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=border, lw=lw, zorder=z + 1))
        self.ax.set_xlim(0, self.W)
        self.ax.set_ylim(self.H, 0)
        n = Node(x, y, w, h)
        n.kind = "image"
        n.stretch = abs((w / h) / ar - 1.0)
        n.container = see_through          # callout leaders may cross an annotated photograph
        n.crop_box = (crop, im.width, im.height)
        return self._register(n, "picture")

    # ------------------------------------------------------------------ text
    def text(self, x, y, s, fs=FS_LABEL, bold=False, italic=False, color=INK, ha="center", va="center", z=6, rot=0,
             owner=None, linespacing=None):
        """Free text; (x, y) is the centre of the text unless ha / va say otherwise. A label drawn on top of a shape
        declares it with owner=shape."""
        t = self.ax.text(x, y, s, fontsize=fs * self.fs_scale, fontweight="bold" if bold else "normal",
                         fontstyle="italic" if italic else "normal", color=color, ha=ha, va=va, zorder=z, rotation=rot,
                         linespacing=linespacing or self.linespacing)
        self.texts.append((t, owner))
        return t

    def title(self, x, y, s, fs=FS_TITLE, ha="left"):
        """Region title, bold, on its baseline: '(1) Observation stream'. ha='right' for a title placed to the left
        of its region (then x is the right end of the title)."""
        return self.text(x, y, s, fs=fs, bold=True, ha=ha, va="baseline")

    def caption(self, x, y, s, ha="center", fs=FS_CAPTION, pitch=11.0, italic=True, color=CAPTION):
        """Small grey caption of one or more lines (separated by newlines); y is the centre of the first line.
        italic=True (default) for a comment: what a picture shows, a condition, the name of a flow.
        italic=False for the plain name of what a box holds ('belief state', 'prediction with uncertainty')."""
        for i, line in enumerate(s.split("\n")):
            self.text(x, y + i * pitch * self.fs_scale, line, fs=fs, color=color, italic=italic, ha=ha)

    # ------------------------------------------------------------------ connectors
    def path(self, pts, arrow=True, lw=None, color=INK, dashed=False, z=5, start_dot=False, head=None):
        """Polyline through pts; the last point is the arrow tip (exactly on the target border)."""
        pts = [tuple(map(float, p)) for p in pts]
        lw = lw or self.lw
        hl, hw = head or self.head
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        for a, b in zip(pts[:-1], pts[1:]):
            self.segs.append((a, b, dashed))
        self.paths.append(dict(pts=pts, arrow=arrow, color=color, lw=lw))
        if arrow:
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            d = np.hypot(x1 - x0, y1 - y0)
            ux, uy = (x1 - x0) / d, (y1 - y0) / d
            bx, by = x1 - ux * hl, y1 - uy * hl
            xs[-1], ys[-1] = bx + ux * 0.6, by + uy * 0.6          # line ends inside the head, never past the tip
            tri = [(x1, y1), (bx - uy * hw / 2, by + ux * hw / 2), (bx + uy * hw / 2, by - ux * hw / 2)]
            self.ax.add_patch(Polygon(tri, closed=True, fc=color, ec=color, lw=0.2, zorder=z + 1, joinstyle="miter"))
            self.tips.append((x1, y1, float(d), hl))
        self.ax.add_line(Line2D(xs, ys, color=color, lw=lw, zorder=z, solid_capstyle="butt", solid_joinstyle="miter",
                                ls=(0, (4, 2.5)) if dashed else "-", dash_capstyle="butt"))
        if start_dot:
            self.dot(pts[0])

    def dot(self, p, r=2.1, color=INK, z=7):
        """Junction dot: put one wherever a line branches off another line."""
        self.ax.add_patch(Circle(p, r, fc=color, ec=color, lw=0, zorder=z))

    def link(self, a, b, how="h", arrow=True, mid=None, label=None, label_at=0.5, **kw):
        """Orthogonal connector between two border points.
        how: 'h' or 'v' (straight; the end point is snapped onto the start coordinate), 'hv', 'vh',
             'hvh' (mid = x of the vertical leg), 'vhv' (mid = y of the horizontal leg).
        label: name of the signal, written beside the first leg (see signal())."""
        (ax_, ay), (bx, by) = a, b
        if how == "h":
            pts = [(ax_, ay), (bx, ay)]
        elif how == "v":
            pts = [(ax_, ay), (ax_, by)]
        elif how == "hv":
            pts = [(ax_, ay), (bx, ay), (bx, by)]
        elif how == "vh":
            pts = [(ax_, ay), (ax_, by), (bx, by)]
        elif how == "hvh":
            m = (ax_ + bx) / 2 if mid is None else mid
            pts = [(ax_, ay), (m, ay), (m, by), (bx, by)]
        elif how == "vhv":
            m = (ay + by) / 2 if mid is None else mid
            pts = [(ax_, ay), (ax_, m), (bx, m), (bx, by)]
        else:
            raise ValueError(how)
        self.path(pts, arrow=arrow, **kw)
        if label:
            self.signal(pts[0], pts[1], label, at=label_at)
        return pts

    def signal(self, a, b, s, at=0.5, gap=9.0, fs=FS_LABEL + 0.6):
        """Name of the signal carried by the segment a -> b: 9 units above a horizontal segment, or 6 units to the
        right of a vertical one, at the fraction `at` of its length. Slightly larger than a label (10.4 pt)."""
        (ax_, ay), (bx, by) = a, b
        gap = gap * (0.45 + 0.55 * self.fs_scale)          # a smaller label sits closer to its line
        if abs(ay - by) <= abs(ax_ - bx):
            return self.text(ax_ + at * (bx - ax_), ay - gap, s, fs=fs)
        return self.text(ax_ + 6.0, ay + at * (by - ay), s, fs=fs, ha="left")

    def callout(self, text, text_xy, pts, ha="left", va="center", fs=FS_LABEL, r=1.9, halo=True, linespacing=None):
        """Label a part of a photograph: the text at text_xy, a thin leader routed through pts with right angles, and
        a dot on the part (the last point). The first point of pts should sit at the edge of the text. The leader has
        a thin white halo so that it stays visible on dark parts of the picture; the dot is black with a white rim.
        Use image(..., see_through=True) for the annotated picture, and photo_xy() to turn pixel coordinates of the
        photograph into figure units."""
        self.text(text_xy[0], text_xy[1], text, fs=fs, ha=ha, va=va, linespacing=linespacing)
        pts = [tuple(map(float, q)) for q in pts]
        if halo:
            xs, ys = [q[0] for q in pts], [q[1] for q in pts]
            self.ax.add_line(Line2D(xs, ys, color="white", lw=self.lw * 2.6, zorder=4.5, solid_capstyle="round",
                                    solid_joinstyle="round"))
        self.path(pts, arrow=False)
        x, y = pts[-1]
        self.ax.add_patch(Circle((x, y), r, fc=INK, ec="white", lw=0.6 * self.lw_scale / 0.56 * 0.5, zorder=7))
        self.markers.append((x, y))

    @staticmethod
    def photo_xy(pic, px, py):
        """Figure coordinates of pixel (px, py) of the ORIGINAL photograph shown in `pic` (crop taken into account)."""
        crop, W0, H0 = pic.crop_box
        if crop:
            l, t = crop[0] * W0 / (crop[2] - crop[0]), crop[1] * H0 / (crop[3] - crop[1])
            fw, fh = W0 / (crop[2] - crop[0]), H0 / (crop[3] - crop[1])     # size of the uncropped original
            l, t = crop[0] * fw, crop[1] * fh
            cw, ch = (crop[2] - crop[0]) * fw, (crop[3] - crop[1]) * fh
        else:
            fw, fh, l, t, cw, ch = W0, H0, 0.0, 0.0, W0, H0
        return (pic.x + (px - l) / cw * pic.w, pic.y + (py - t) / ch * pic.h)

    def fanout(self, start, targets, x, dashed=False):
        """One source feeding several blocks: a trunk from `start` to the vertical bus at `x`, a junction dot, and one
        arrow per target. targets are border anchors on the right of the bus, typically t.l() or t.l(at=y). Lines
        never cross because every branch leaves the bus on its own row; order does not matter."""
        (sx, sy) = start
        self.path([start, (x, sy)], arrow=False, dashed=dashed)
        ys = [sy] + [p[1] for p in targets]
        if len(targets) > 1 or abs(targets[0][1] - sy) > 0.5:
            self.dot((x, sy))
        for p in targets:
            if abs(p[1] - sy) < 0.5:
                self.path([(x, sy), p], dashed=dashed)
            else:
                self.path([(x, sy), (x, p[1]), p], dashed=dashed)
        return (x, min(ys)), (x, max(ys))

    def encoder_column(self, rows, x_text, x_trap, y_first, pitch, bus_x, w=42, h=26, fs=FS_LABEL):
        """The input side of most architecture figures: one row per sensor, 'label -> small arrow -> trapezoid', and
        a vertical bus that collects the encoder outputs. rows: (label, encoder text, style[, dashed]).
        A sensor that is used raw, without a learned encoder, gets None as encoder text: only its label and a line to
        the bus are drawn (never draw an encoder that does not exist).
        Returns [(trapezoid or None, y of the row)]; continue from the bus with f.link((bus_x, y), target.l(), 'h',
        start_dot=True)."""
        out = []
        for i, row in enumerate(rows):
            lab, enc, sty = row[0], row[1], row[2]
            dashed = len(row) > 3 and row[3]
            yc = y_first + i * pitch
            self.text(x_text, yc, lab, fs=fs, ha="right")
            if enc is None:
                self.link((x_text + 3, yc), (bus_x, yc), "h", arrow=False, dashed=dashed)
                out.append((None, yc))
                continue
            t = self.trap(x_trap, yc - h / 2, w, h, enc, style=sty, fs=fs + 0.6)
            self.link((x_text + 3, yc), t.l(at=yc), "h", dashed=dashed, head=(6.5, 4.4))
            self.link(t.r(at=yc), (bus_x, yc), "h", arrow=False, dashed=dashed)
            out.append((t, yc))
        self.path([(bus_x, out[0][1]), (bus_x, out[-1][1])], arrow=False)
        return out

    # ------------------------------------------------------------------ checks
    def lint(self, tol=0.6, min_rel=0.011, verbose=True):
        """Check the layout rules. Returns the list of problems (empty when the figure is clean).
        tol: tolerance in units; min_rel: smallest allowed font size as a fraction of the figure width."""
        self.fig.canvas.draw()
        rend = self.fig.canvas.get_renderer()
        inv = self.ax.transData.inverted()
        tb = []
        for art, owner in self.texts:
            s = art.get_text()
            if not s.strip():
                continue
            (xa, ya), (xb, yb) = inv.transform(art.get_window_extent(rend).get_points())
            tb.append((min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb), s.replace("\n", " ")[:38], owner, art))
        out = []
        solid = [n for n in self.nodes if not n.container]

        # 1. every arrow tip must sit on the border of a shape (and not on a rounded corner)
        for (x, y, seglen, hl) in self.tips:
            hit = [n for n in self.nodes if n.on_border((x, y), tol)]
            if not hit:
                near = min(self.nodes, key=lambda n: n.border_dist((x, y))) if self.nodes else None
                gap = near.border_dist((x, y)) if near else float("nan")
                out.append("arrow tip at (%.0f, %.0f) touches no border; the nearest shape '%s' is %.1f units away"
                           % (x, y, near.label if near else "", gap))
            for n in hit:
                if n.kind == "box" and n.radius > 0:
                    corners = n.outline()
                    if min(math.hypot(x - cx, y - cy) for cx, cy in corners) < 0.8 * n.radius:
                        out.append("arrow tip at (%.0f, %.0f) lands on the rounded corner of '%s'" % (x, y, n.label))
            if seglen < hl + 2.0:
                out.append("arrow ending at (%.0f, %.0f): its last segment is %.1f units long for a head of %.1f, so "
                           "no shaft is visible; move the blocks apart" % (x, y, seglen, hl))

        # 1b. the start of every connector, and the end of a plain line, is attached to something: a border, another
        #     connector (a junction or a bus), or the label it leaves from
        def attached(p, own, allow_label):
            if any(n.on_border(p, tol) for n in self.nodes):
                return True
            if any(math.hypot(p[0] - m[0], p[1] - m[1]) <= tol for m in self.markers):
                return True
            for j, q in enumerate(self.paths):
                if j != own and any(_dist_point_seg(p, a, b) <= tol for a, b in zip(q["pts"][:-1], q["pts"][1:])):
                    return True
            if allow_label:
                for (x0, y0, x1, y1, _s, owner, _a) in tb:
                    if owner is None and x0 - 8 <= p[0] <= x1 + 8 and y0 - 6 <= p[1] <= y1 + 6:
                        return True
            return False

        for i, q in enumerate(self.paths):
            ends = [(q["pts"][0], "start", True)] + ([] if q["arrow"] else [(q["pts"][-1], "end", False)])
            for p, name, lab in ends:
                if not attached(p, i, lab):
                    out.append("connector %s at (%.0f, %.0f) is attached to nothing: use an anchor of a shape, or a "
                               "point of another line" % (name, p[0], p[1]))
            if str(q["color"]).lower() not in ("#000000", "black", "k") or q["lw"] > 1.2:
                out.append("connector from (%.0f, %.0f) is colored or thick: connectors are thin and black"
                           % q["pts"][0])
            for (px, py) in q["pts"]:
                if min(px, py, self.W - px, self.H - py) < 3.0:
                    out.append("connector point (%.0f, %.0f) is less than 3 units from the canvas edge" % (px, py))
                    break

        # 2. connectors run at right angles and never through a shape
        for (a, b, _) in self.segs:
            if abs(a[0] - b[0]) > 0.05 and abs(a[1] - b[1]) > 0.05:
                out.append("oblique segment (%.0f, %.0f) -> (%.0f, %.0f): route it with right angles" % (a + b))
            L = math.hypot(b[0] - a[0], b[1] - a[1])
            ns = max(2, int(L / 0.5))
            for n in solid:
                if (max(a[0], b[0]) < n.x or min(a[0], b[0]) > n.x + n.w or max(a[1], b[1]) < n.y
                        or min(a[1], b[1]) > n.y + n.h):
                    continue
                if any(n.strictly_inside((a[0] + (b[0] - a[0]) * k / ns, a[1] + (b[1] - a[1]) * k / ns), tol)
                       for k in range(1, ns)):
                    out.append("line (%.0f, %.0f) -> (%.0f, %.0f) passes through %s '%s'" % (a + b + (n.kind, n.label)))

        # 3. no connector through a label
        for (x0, y0, x1, y1, s, owner, art) in tb:
            for (a, b, _) in self.segs:
                if _clip_len(a, b, x0 + 0.8, y0 + 0.8, x1 - 0.8, y1 - 0.8) > 0.5:
                    out.append("line (%.0f, %.0f) -> (%.0f, %.0f) crosses the label '%s'" % (a + b + (s,)))
                    break

        # 4. the text of a shape stays inside it
        for (x0, y0, x1, y1, s, owner, art) in tb:
            if owner is None or owner.container:
                continue
            pts = [(x0 + 0.5, y0 + 0.5), (x1 - 0.5, y0 + 0.5), (x1 - 0.5, y1 - 0.5), (x0 + 0.5, y1 - 0.5)]
            if not all(owner.covers(p, 0.3) for p in pts):
                out.append("text '%s' overflows its %s (text %.0f x %.0f, shape %.0f x %.0f)"
                           % (s, owner.kind, x1 - x0, y1 - y0, owner.w, owner.h))
            elif owner.kind == "box" and (x0 - owner.x < 2.0 or owner.x + owner.w - x1 < 2.0):
                out.append("text '%s' almost touches the side of its box (less than 2 units of margin)" % s)

        # 5. labels do not overlap each other, stay on the canvas, and are large enough to read
        for i in range(len(tb)):
            a = tb[i]
            if a[0] < -0.5 or a[1] < -0.5 or a[2] > self.W + 0.5 or a[3] > self.H + 0.5:
                out.append("text '%s' leaves the canvas" % a[4])
            for j in range(i + 1, len(tb)):
                c = tb[j]
                if min(a[2], c[2]) - max(a[0], c[0]) > 1.0 and min(a[3], c[3]) - max(a[1], c[1]) > 1.0:
                    out.append("labels overlap: '%s' and '%s'" % (a[4], c[4]))
        width_pt = self.W * self.unit * 72.0
        floor_pt = self.min_pt if self.min_pt else min_rel * width_pt
        small = sorted({round(art.get_fontsize(), 1) for (_, _, _, _, _, _, art) in tb if art.get_fontsize() < floor_pt - 0.05})
        if small and self.min_pt:
            out.append("font sizes %s pt are below %.1f pt: too small in print" % (small, floor_pt))
        elif small:
            out.append("font sizes %s pt are below %.1f pt (%.1f%% of the figure width): hard to read on a shared screen"
                       % (small, min_rel * width_pt, 100 * min_rel))

        # 6. free text over a picture or a filled shape (a caption that slid onto a box, even partly)
        for (x0, y0, x1, y1, s, owner, art) in tb:
            if owner is not None:
                continue
            probes = [((x0 + x1) / 2, (y0 + y1) / 2), (x0 + 1, y0 + 1), (x1 - 1, y0 + 1), (x1 - 1, y1 - 1), (x0 + 1, y1 - 1),
                      ((x0 + x1) / 2, y0 + 1), ((x0 + x1) / 2, y1 - 1)]
            for n in solid:
                if any(n.strictly_inside(p, 1.0) for p in probes):
                    out.append("free label '%s' lies on %s '%s' (if it belongs there, pass owner=shape)" % (s, n.kind, n.label))
                    break

        # 6b. one key box, short labels in shapes, no typed arrows, shapes away from the canvas edge
        keys = [n for n in self.nodes if n.style == KEY]
        if len(keys) > 1:
            out.append("%d saturated key boxes (%s): a figure has one key state" % (len(keys), ", ".join("'%s'" % n.label for n in keys)))
        for art, owner in self.texts:
            raw = art.get_text()
            if "->" in raw or "=>" in raw or u"\u2192" in raw:
                out.append("typed arrow in the text '%s': draw a connector, or use words" % raw.replace("\n", " ")[:38])
            if owner is None or owner.container or owner.kind not in ("box", "trap"):
                continue
            lines = raw.split("\n")
            words = max(len([w for w in _strip_math(l).split() if w]) for l in lines)
            if len(lines) > 2 or words > 6:
                out.append("label '%s' of a %s has %d lines and up to %d words per line: a label is one to four words, "
                           "two lines at most; sentences go to the caption" % (raw.replace("\n", " ")[:38], owner.kind, len(lines), words))
        for n in solid:
            if min(n.x, n.y, self.W - n.x - n.w, self.H - n.y - n.h) < 4.0:
                out.append("%s '%s' is less than 4 units from the canvas edge" % (n.kind, n.label))

        # 7. pictures keep their aspect ratio
        for n in self.nodes:
            if n.kind == "image" and getattr(n, "stretch", 0) > 0.03:
                out.append("picture at (%.0f, %.0f) is stretched by %.0f%%: give only w or only h, or crop it"
                           % (n.x, n.y, 100 * n.stretch))

        seen, uniq = set(), []
        for w in out:
            if w not in seen:
                seen.add(w)
                uniq.append(w)
        if verbose:
            if uniq:
                print("figlib lint: %d problem(s)" % len(uniq))
                for w in uniq:
                    print("  - " + w)
            else:
                print("figlib lint: clean (%d shapes, %d connectors, %d arrow tips, %d labels). It cannot judge balance, "
                      "alignment or wording: look at the picture, the tip sheet and the zoom tiles."
                      % (len(self.nodes), len(self.paths), len(self.tips), len(tb)))
        return uniq

    def debug_grid(self, step=50, color="#D94F4F"):
        """Coordinate grid with numbers, to place shapes while composing. Call it last; remove it for the final."""
        for x in range(0, int(self.W) + 1, step):
            self.ax.add_line(Line2D([x, x], [0, self.H], color=color, lw=0.25, alpha=0.5, zorder=20))
            self.ax.text(x + 1, 6, str(x), fontsize=5, color=color, zorder=21)
        for y in range(0, int(self.H) + 1, step):
            self.ax.add_line(Line2D([0, self.W], [y, y], color=color, lw=0.25, alpha=0.5, zorder=20))
            self.ax.text(2, y - 1, str(y), fontsize=5, color=color, zorder=21)

    def save(self, path, pad=0.0, lint=True, grid=False):
        """Write the PNG (300 dpi) and print the lint report. Returns the list of problems.
        grid=True draws the coordinate grid on top (a working view: save it under another name)."""
        problems = self.lint() if lint else []
        if grid:
            self.debug_grid()
        self.fig.savefig(path, dpi=self.dpi, facecolor="white", pad_inches=pad)
        if self.pdf and not grid:                          # vector copy at the exact printed size, for \includegraphics
            for art in getattr(self, "_images", []):
                art.set_interpolation("none")             # embed photographs unresampled (see image())
            self.fig.savefig(os.path.splitext(path)[0] + ".pdf", facecolor="white", pad_inches=pad)
        plt.close(self.fig)
        self.saved = path
        return problems

    def preview(self, png=None, out=None, width=1000):
        """The figure as the audience sees it: reduced to `width` pixels (a figure across a slide shared in a video
        call is about 1000 pixels wide). If a label cannot be read here, it is too small."""
        png = png or self.saved
        out = out or png[:-4] + "_preview.png"
        im = Image.open(png).convert("RGB")
        im.resize((width, max(1, round(im.height * width / im.width))), Image.LANCZOS).save(out)
        return out

    def zoom_tiles(self, png=None, n=3, overlap=0.08):
        """Cut the saved PNG into n overlapping tiles across its width, at full resolution, so that every part can be
        looked at enlarged. Small collisions (an accent touching the line above, a label 1 unit from a line) only
        show at this scale. Returns the list of files."""
        png = png or self.saved
        im = Image.open(png).convert("RGB")
        w = im.width / float(n)
        files = []
        for i in range(n):
            x0 = max(0, int(i * w - overlap * w))
            x1 = min(im.width, int((i + 1) * w + overlap * w))
            f = png[:-4] + "_zoom%d.png" % (i + 1)
            im.crop((x0, 0, x1, im.height)).save(f)
            files.append(f)
        return files

    def tip_sheet(self, png=None, out=None, half=18, zoom=3, cols=8):
        """Contact sheet with an enlarged crop around every arrow tip of the saved PNG, numbered in drawing order.
        Look at it before delivering: each head must touch its border, with no gap and no overshoot."""
        png = png or self.saved
        out = out or png[:-4] + "_tips.png"
        im = Image.open(png).convert("RGB")
        s = self.dpi * self.unit                          # pixels per unit
        cell = int(2 * half * s * zoom)
        head = 28                                         # strip above each crop for its number
        rows = max(1, int(math.ceil(len(self.tips) / float(cols))))
        sheet = Image.new("RGB", (cols * (cell + 4) + 4, rows * (cell + head + 4) + 4), "#BBBBBB")
        dr = ImageDraw.Draw(sheet)
        try:
            font = ImageFont.truetype("arial.ttf", 22)
        except Exception:
            font = ImageFont.load_default()
        for i, (x, y, _, _) in enumerate(self.tips):
            side = int(2 * half * s)
            pad = Image.new("RGB", (side, side), "white")                 # outside the canvas is white, not black
            bx, by = int((x - half) * s), int((y - half) * s)
            src = im.crop((max(0, bx), max(0, by), min(im.width, bx + side), min(im.height, by + side)))
            pad.paste(src, (max(0, -bx), max(0, -by)))
            c = pad.resize((cell, cell), Image.LANCZOS)
            ox, oy = 4 + (i % cols) * (cell + 4), 4 + (i // cols) * (cell + head + 4)
            dr.rectangle((ox, oy, ox + cell, oy + head), fill="white")
            dr.text((ox + 6, oy + 2), "%d  at (%.0f, %.0f)" % (i + 1, x, y), fill="#C00000", font=font)
            sheet.paste(c, (ox, oy + head))
        sheet.save(out)
        return out
