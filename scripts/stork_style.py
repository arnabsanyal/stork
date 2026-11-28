"""Shared figure style for the STORK paper (data figures and concept figures).

Design language follows the authors' LazyWeights paper (arXiv:2611.17108): black/gray line art, Times text to
match the body font, and one theme accent. Here the accent is #990000 (crimson) instead of navy.

Precision is ordinal, so it is a one-hue lightness ramp: FP16 is the charcoal baseline, 8-bit is the theme
crimson, MXFP6 and MXFP4 are progressively lighter crimson tints. The two light tints are below 3:1 contrast
on white, so every use carries a secondary encoding (marker shape, outline, or a direct label).
Checked with the dataviz palette validator: CVD worst adjacent dE 8.0, normal-vision worst adjacent dE 15.5.
"""
import os

import matplotlib
from matplotlib import font_manager

THEME = "#990000"
THEME_DARK = "#5C0A0A"
THEME_TINT = "#F5E6E6"      # light fill (shaded regions, highlight bands)
THEME_TINT2 = "#EBCCCC"
INK = "#1A1A1A"             # primary text / strokes
INK2 = "#4D4D4D"            # secondary text, axes
MUTED = "#8C8C8C"
RULE = "#D4D4D4"            # grid, separators
FILL = "#EDEDED"            # neutral fill
SLATE = "#4A5C6E"           # cool pole of the diverging map only

PREC = {"fp": "#2B2B2B", "8bit": THEME, "mxfp6": "#D2553A", "mxfp4": "#E8977A"}
OPTCOL = {"fp": PREC["fp"], "chameleon_a8": THEME, "mxfp8": THEME, "int8s": THEME, "mxfp6": PREC["mxfp6"],
          "mxfp4": PREC["mxfp4"]}
# secondary encoding: marker shape, and hollow markers for the 8-bit variants
MARK = {"fp": "s", "chameleon_a8": "o", "mxfp8": "D", "int8s": "^", "mxfp6": "s", "mxfp4": "v"}
HOLLOW = {"mxfp8", "int8s"}
DIVERGING = [SLATE, "#F3F1EE", THEME]   # FP16 wins <- neutral -> option wins


def _font():
    # Liberation Serif: TrueType, metric-compatible with Times (the body font); embeds cleanly as Type 42.
    if any("Liberation Serif" == f.name for f in font_manager.fontManager.ttflist):
        return "Liberation Serif"
    for d in ("/usr/share/texmf/fonts/opentype/public/tex-gyre", "/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre"):
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.startswith("texgyretermes") and f.endswith(".otf"):
                    font_manager.fontManager.addfont(os.path.join(d, f))
            return "TeX Gyre Termes"
    return "Times New Roman"


def apply():
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": [_font(), "Times New Roman", "DejaVu Serif"], "font.size": 8,
        "mathtext.fontset": "stix", "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2, "axes.linewidth": 0.7,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.5, "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300,
    })
