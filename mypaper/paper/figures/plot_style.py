"""JSS 科研出版级统一绘图样式模块（规则 7：杜绝硬编码字号与样式，PDF + 300 DPI PNG）。"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe-Ito colorblind-safe publication palette
PALETTE = {
    "B4": "#0072B2",            # Deep blue (baseline)
    "B5": "#D55E00",            # Vermilion (dynamic cost-routed)
    "B3_FIXED": "#009E73",      # Bluish green (fixed-order strong control)
    "neutral": "#4D4D4D",       # Dark gray
    "accent": "#CC79A7",        # Reddish purple
    "light_grid": "#E5E5E5",
}


def apply_jss_style() -> None:
    """Inject uniform Journal of Systems and Software (Elsevier) publication rcParams."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "grid.color": PALETTE["light_grid"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,      # TrueType (zero Type 3 fonts)
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
    })


def save_publication_figure(fig: plt.Figure, out_stem) -> tuple:
    """Export both vector PDF and 300-DPI PNG for a publication figure."""
    pdf_path = out_stem.with_suffix(".pdf")
    png_path = out_stem.with_suffix(".png")
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    return pdf_path, png_path
