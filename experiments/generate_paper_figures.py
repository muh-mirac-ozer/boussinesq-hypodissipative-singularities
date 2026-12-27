"""Regenerate publication-grade Physica D Figures 1-7 from verified data/ archives."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments import (  # noqa: E402
    exp02_2d_regime1_corridor_and_stokes as exp02,
    exp03_2d_regime2_thermal_and_graded as exp03,
    exp04_2d_weighted_cap_96x68 as exp04b,
    exp04_2d_weighted_cap_arb as exp04a,
    exp06_3d_freespace_subcorridor as exp06,
    exp07_3d_cylindrical_homotopy_and_imex as exp07,
    plot_fig03_bistable_and_adaptive as fig03,
)

FIG_DIR = PROJECT_ROOT / "figures"
MS_FIG_DIR = PROJECT_ROOT / "manuscript/figures"


def apply_physicad_rcparams() -> None:
    """Enforce consistent Times/STIX serif styling and pure white backgrounds."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


def _route_targets() -> None:
    """Point experiment plotting helpers to clean Paper 2 filenames under figures/."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    exp02.FIG_PDF = FIG_DIR / "fig01_regime1_corridor.pdf"
    exp02.FIG_PNG = FIG_DIR / "fig01_regime1_corridor.png"
    exp03.FIG_PDF = FIG_DIR / "fig02_regime1_stokes_imex_and_thermal.pdf"
    exp03.FIG_PNG = FIG_DIR / "fig02_regime1_stokes_imex_and_thermal.png"
    exp04a.FIG_PDF = FIG_DIR / "fig04_weighted_resolvent_and_arb.pdf"
    exp04a.FIG_PNG = FIG_DIR / "fig04_weighted_resolvent_and_arb.png"
    exp04b.FIG_PDF = FIG_DIR / "fig05_direct_twoinv_96x68_cap.pdf"
    exp04b.FIG_PNG = FIG_DIR / "fig05_direct_twoinv_96x68_cap.png"
    exp06.FIG_PDF = FIG_DIR / "fig06_3d_freespace_subcorridor.pdf"
    exp06.FIG_PNG = FIG_DIR / "fig06_3d_freespace_subcorridor.png"
    exp07.FIG_PDF = FIG_DIR / "fig07_3d_cylindrical_wall_homotopy.pdf"
    exp07.FIG_PNG = FIG_DIR / "fig07_3d_cylindrical_wall_homotopy.png"


def generate_all_figures() -> list[Path]:
    """Generate Figures 1-7 as vector PDF and 300-DPI PNG under figures/ and manuscript/figures/."""
    apply_physicad_rcparams()
    _route_targets()
    generated: list[Path] = []

    p1 = json.loads((PROJECT_ROOT / "data/exp02_regime1_corridor.json").read_text(encoding="utf-8"))
    with np.load(PROJECT_ROOT / "data/exp02_regime1_corridor.npz") as z1:
        exp02.plot_corridor_figure(p1, z1)
    generated.extend([exp02.FIG_PDF, exp02.FIG_PNG])

    p2 = json.loads((PROJECT_ROOT / "data/exp03_regime2_thermal.json").read_text(encoding="utf-8"))
    with np.load(PROJECT_ROOT / "data/exp03_regime2_thermal.npz") as z2:
        exp03.plot_discovery_figure(p2, z2)
    generated.extend([exp03.FIG_PDF, exp03.FIG_PNG])

    f3_pdf, f3_png = fig03.plot_bistable_and_adaptive()
    generated.extend([f3_pdf, f3_png])

    p4 = json.loads((PROJECT_ROOT / "data/exp04_weighted_cap_arb.json").read_text(encoding="utf-8"))
    with np.load(PROJECT_ROOT / "data/exp04_weighted_cap_arb.npz") as z4:
        exp04a.plot_weighted_cap_figure(p4, z4)
    generated.extend([exp04a.FIG_PDF, exp04a.FIG_PNG])

    p5 = json.loads((PROJECT_ROOT / "data/exp04_twoinv_and_graded.json").read_text(encoding="utf-8"))
    with np.load(PROJECT_ROOT / "data/exp04_twoinv_and_graded.npz") as z5:
        exp04b.make_figure(p5, z5)
    generated.extend([exp04b.FIG_PDF, exp04b.FIG_PNG])

    p6 = json.loads((PROJECT_ROOT / "data/exp06_3d_freespace_subcorridor.json").read_text(encoding="utf-8"))
    with np.load(PROJECT_ROOT / "data/exp06_3d_freespace_subcorridor.npz") as z6:
        exp06.make_figure(p6, z6)
    generated.extend([exp06.FIG_PDF, exp06.FIG_PNG])

    p7 = json.loads((PROJECT_ROOT / "data/exp07_3d_cylindrical_homotopy.json").read_text(encoding="utf-8"))
    with np.load(PROJECT_ROOT / "data/exp07_3d_cylindrical_homotopy.npz") as z7:
        exp07.make_figure(p7, z7)
    generated.extend([exp07.FIG_PDF, exp07.FIG_PNG])

    for path in generated:
        shutil.copy2(path, MS_FIG_DIR / path.name)

    return generated


if __name__ == "__main__":
    outs = generate_all_figures()
    for path in outs:
        print(f"Generated: {path}")
