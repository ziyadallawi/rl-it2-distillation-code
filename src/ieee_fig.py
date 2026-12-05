"""Minimal IEEE figure style (single column 3.5 in, double 7.16 in), vector PDF + PNG preview."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = 3.5
DCOL = 7.16
STYLES = {  # colorblind-safe (Okabe-Ito) + distinct line styles for grayscale print
    "Teacher (PPO)": dict(color="#000000", ls="-"),
    "IT2-TSK": dict(color="#D55E00", ls="--"),
    "T1-TSK": dict(color="#0072B2", ls="-."),
    "PID": dict(color="#009E73", ls=":"),
    "Reference": dict(color="#999999", ls="-", lw=0.8),
}


def apply():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.1,
        "axes.grid": True, "grid.linewidth": 0.3, "grid.alpha": 0.5,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    })


def save(fig, path_no_ext):
    fig.savefig(path_no_ext + ".pdf")
    fig.savefig(path_no_ext + ".png", dpi=200)
    plt.close(fig)
