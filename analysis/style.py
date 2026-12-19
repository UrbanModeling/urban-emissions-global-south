"""Shared figure style: Helvetica/Arial 7 pt, thin black left/bottom axes, no gridlines, point estimates
with whiskers, frameless legends."""
import matplotlib as mpl

NAVY, ORANGE, RED, GREY = '#1f2d52', '#e78828', '#ca162e', '#a6a6a6'
TEAL, GREEN, PALE = '#86bbbc', '#6e9953', '#c3f4f6'
INK, INK2, MUTED, LIGHT, BAND = '#000000', '#333333', '#7f7f7f', '#d9d9d9', '#efefef'

# conceptual colours for the two growth dimensions (maps, flowchart, curves)
C_URBAN, C_HEIGHT = '#3b6fa8', ORANGE          # outward (built-up) / upward (height)

DASH = (0, (3, 2))


def apply():
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'],
        'mathtext.default': 'regular', 'mathtext.fontset': 'custom',
        'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
        'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7, 'axes.titleweight': 'normal',
        'axes.titlepad': 4, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
        'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': INK,
        'xtick.color': INK, 'ytick.color': INK,
        'axes.linewidth': 0.5, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': False, 'axes.axisbelow': True,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5, 'xtick.major.pad': 2, 'ytick.major.pad': 2,
        'axes.labelpad': 3, 'lines.linewidth': 1.0, 'lines.solid_capstyle': 'butt',
        'legend.frameon': False, 'legend.handlelength': 1.4, 'legend.handletextpad': 0.4,
        'legend.borderaxespad': 0.3, 'legend.labelspacing': 0.35,
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'savefig.dpi': 450, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    })


def panel_tag(ax, s, x=-0.02, y=1.04, **kw):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight='bold', ha='right', va='bottom',
            color=INK, **kw)


def zero(ax, horizontal=True, v=0):
    (ax.axvline if horizontal else ax.axhline)(v, color=INK, lw=0.5, ls=DASH, zorder=1)
