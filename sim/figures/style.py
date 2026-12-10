"""Physical figure sizes and shared Automatica typography."""

SINGLE = (3.5, 2.65)
DOUBLE = (7.1, 2.80)
EXPORT = {"bbox_inches": "tight", "pad_inches": 0.06}
WALL = "#B2182B"
FORBIDDEN = dict(facecolor="#EFEFEF", edgecolor="#CCCCCC", hatch="///", linewidth=0, zorder=0)

COLORS = dict(proposed="#0072B2", nominal="#333333", robust="#D55E00",
              linear="#715296", feedback="#008867", uniform="#A44C26")
STYLES = dict(proposed="-", nominal="--", robust="-.", linear=":",
              feedback=(0,(5,2,1,2,1,2)), uniform="--")


def apply_style(plt):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "axes.linewidth": 0.75,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.top": True,
        "ytick.right": True,
        "axes.grid": True,
        "grid.color": "#D8D8D8",
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.8,
        "axes.formatter.useoffset": False,
    })
