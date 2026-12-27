"""Generate deterministic vector Graphical Abstract (PDF & 1920x1080 PNG) for Paper 2."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = PROJECT_ROOT / "figures/graphical_abstract.pdf"
OUT_PNG = PROJECT_ROOT / "figures/graphical_abstract.png"
MS_FIG_DIR = PROJECT_ROOT / "manuscript/figures"

BLACK = "#111111"
NAVY = "#1B365D"
CRIMSON = "#9B2226"
TEAL = "#1D6F63"
SLATE = "#5A6577"
LIGHT_BG = "#F6F8FA"
CARD_EDGE = "#CBD5E1"


def _load_metrics() -> dict:
    """Load exact verified numerical series and bounds from data/."""
    with np.load(PROJECT_ROOT / "data/exp02_regime1_corridor.npz") as z2:
        tau_reg1 = z2["g64x48_L20_tau"].astype(np.float64)
        alpha_reg1 = z2["g64x48_L20_alpha"].astype(np.float64)

    j_st = json.loads((PROJECT_ROOT / "data/exp02_stokes_and_pde.json").read_text(encoding="utf-8"))
    fold_80 = j_st["flagship_80x56_regime1"]["fold"]
    tau_fold = float(fold_80["tau_at_fold"])
    alpha_fold = float(fold_80["alpha_max_interp"])
    alpha_sb = float(j_st["stokes_multigrid"]["alpha_sb_best"])

    j_arb = json.loads((PROJECT_ROOT / "data/exp04_weighted_cap_arb.json").read_text(encoding="utf-8"))
    delta_alpha_bistable = float(j_arb["arb_50digit_certification"]["delta_alpha_bistable_correlated"]["mid"])

    with np.load(PROJECT_ROOT / "data/exp09_2d_regime2a_adaptive_Lr.npz") as z9:
        kappa_r2 = z9["pr1_g64x48_kappa"].astype(np.float64)
        tau_reg2 = kappa_r2 / (1.0 + kappa_r2)
        alpha_reg2 = z9["pr1_g64x48_alpha"].astype(np.float64)
        kappa_nu0 = z9["nu0_g64x48_kappa"].astype(np.float64)
        tau_nu0 = kappa_nu0 / (1.0 + kappa_nu0)
        alpha_nu0 = z9["nu0_g64x48_alpha"].astype(np.float64)

    j_sep = json.loads((PROJECT_ROOT / "data/exp08_2d_bistable_separatrix.json").read_text(encoding="utf-8"))
    g_sep = j_sep["grids"]["g48x32_L20"]
    tau_up = float(g_sep["dyn_gauge"]["upper_tau_eff"])
    tau_low = float(g_sep["dyn_gauge"]["lower_tau_eff"])
    alpha_bi = float(g_sep["pair"]["alpha_bi"])
    dt_rel = float(g_sep["dt_convergence_full_trajectory"]["U_final_rel_inf"])

    j_two = json.loads((PROJECT_ROOT / "data/exp04_twoinv_and_graded.json").read_text(encoding="utf-8"))
    lad = j_two["part_b"]["ladder"]
    cap_bars = {
        "euler": (
            float(lad["euler"]["g96x68_L20"]["budget"]["kappa_crude_l2"]),
            float(lad["euler"]["g96x68_L20"]["budget"]["kappa_dir"]),
        ),
        "viscous": (
            float(lad["viscous"]["g96x68_L20"]["budget"]["kappa_crude_l2"]),
            float(lad["viscous"]["g96x68_L20"]["budget"]["kappa_dir"]),
        ),
        "stokes": (
            float(lad["stokes"]["g96x68_L20"]["budget"]["kappa_crude_l2"]),
            float(lad["stokes"]["g96x68_L20"]["budget"]["kappa_dir"]),
        ),
    }

    j_3d_hi = json.loads((PROJECT_ROOT / "data/exp06_3d_freespace_high_alpha.json").read_text(encoding="utf-8"))
    n_3d_roots = int(j_3d_hi["combined_nontrivial_roots_found"])
    n_3d_searches = int(j_3d_hi["combined_with_subcorridor_total_searches"])

    return {
        "tau_reg1": tau_reg1,
        "alpha_reg1": alpha_reg1,
        "tau_fold": tau_fold,
        "alpha_fold": alpha_fold,
        "alpha_sb": alpha_sb,
        "delta_alpha": delta_alpha_bistable,
        "tau_reg2": tau_reg2,
        "alpha_reg2": alpha_reg2,
        "tau_nu0": tau_nu0,
        "alpha_nu0": alpha_nu0,
        "tau_up": tau_up,
        "tau_low": tau_low,
        "alpha_bi": alpha_bi,
        "dt_rel": dt_rel,
        "cap_bars": cap_bars,
        "n_3d_roots": n_3d_roots,
        "n_3d_searches": n_3d_searches,
    }


def _draw_polar_mesh(ax: plt.Axes) -> None:
    """Draw polar quarter-plane grid with angular clustering tightly along wall phi -> 0 (y = 0)."""
    ax.set_xlim(-0.08, 1.18)
    ax.set_ylim(-0.16, 1.16)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.plot([0.0, 1.06], [0.0, 0.0], color=CRIMSON, lw=1.6, zorder=4)
    ax.plot([0.0, 0.0], [0.0, 1.03], color=NAVY, lw=1.2, ls="-", zorder=4)

    t = np.linspace(0.0, 1.0, 9)[1:]
    radii = (t**1.65) * 0.96
    phi_arc = np.linspace(0.0, 0.5 * np.pi, 120)
    for rv in radii:
        ax.plot(rv * np.cos(phi_arc), rv * np.sin(phi_arc), color=SLATE, lw=0.55, alpha=0.55)

    eta = np.linspace(0.0, 1.0, 13)
    phis = 0.5 * np.pi * (eta**2.4)
    for idx, ph in enumerate(phis):
        if idx == 0:
            continue
        col = TEAL if ph < 0.14 else NAVY
        alph = 0.88 if ph < 0.14 else 0.55
        lw = 0.85 if ph < 0.14 else 0.55
        ax.plot([0.0, 0.98 * np.cos(ph)], [0.0, 0.98 * np.sin(ph)], color=col, lw=lw, alpha=alph)

    ax.text(0.54, -0.09, r"Wall $\phi \to 0$ ($y=0$, clustered)", fontsize=6.0, color=CRIMSON, ha="center", va="top")
    ax.text(0.03, 1.06, r"$\phi=\pi/2$", fontsize=5.8, color=NAVY, ha="left", va="bottom")
    ax.text(0.92, 0.54, r"$(r,\phi)$", fontsize=6.4, color=BLACK, fontweight="bold")


def generate_graphical_abstract() -> tuple[Path, Path]:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
        }
    )

    m = _load_metrics()
    # 16:9 landscape at 300 DPI -> exact 1920 x 1080 px
    fig = plt.figure(figsize=(6.4, 3.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    panel_specs = [
        (0.015, 0.035, 0.285, 0.93, "1. Unregularized Polar Spectral &\nFractional Framework"),
        (0.312, 0.035, 0.376, 0.93, "2. 2D Boussinesq Corridor, Saddle &\nAdaptive Thermal Descent"),
        (0.700, 0.035, 0.285, 0.93, "3. Weighted Resolvent Bounds &\n3D Geometric Contrast"),
    ]
    for x0, y0, pw, ph, title in panel_specs:
        outer = FancyBboxPatch(
            (x0, y0),
            pw,
            ph,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            facecolor="#FFFFFF",
            edgecolor=CARD_EDGE,
            linewidth=0.9,
        )
        ax_bg.add_patch(outer)
        header = patches.Rectangle((x0, y0 + ph - 0.100), pw, 0.100, facecolor=NAVY, edgecolor="none")
        ax_bg.add_patch(header)
        ax_bg.text(
            x0 + 0.5 * pw,
            y0 + ph - 0.050,
            title,
            color="#FFFFFF",
            fontsize=6.15,
            fontweight="bold",
            ha="center",
            va="center",
            linespacing=1.15,
        )

    # ------------------------------------------------------------------
    # LEFT PANEL: Polar mesh + operator pipeline
    # ------------------------------------------------------------------
    ax_mesh = fig.add_axes([0.045, 0.545, 0.225, 0.295])
    _draw_polar_mesh(ax_mesh)

    box_w = 0.245
    box_x = 0.035
    flow_steps = [
        (0.40, 0.105, r"Polar Gradient $(\Omega,\Xi,H),\;\mathbf{f}\equiv 0$", r"Separable Schur Poisson & curl-free identity"),
        (0.255, 0.105, r"Row-Scaled Balakrishnan $(-\Delta)^\alpha$", r"Hankel err. $1.1\times 10^{-11}$; adaptive $L_r$"),
        (0.11, 0.105, r"FGMRES, IMEX & SDIRK2 Solvers", r"Newton lock $\|F\|_\infty < 10^{-12}$; $L^2_w$ CAP"),
    ]
    for idx, (by, bh, l1, l2) in enumerate(flow_steps):
        box = FancyBboxPatch(
            (box_x, by),
            box_w,
            bh,
            boxstyle="round,pad=0.0,rounding_size=0.008",
            facecolor=LIGHT_BG,
            edgecolor=NAVY,
            linewidth=0.85,
        )
        ax_bg.add_patch(box)
        ax_bg.text(box_x + 0.5 * box_w, by + 0.068, l1, color=BLACK, fontsize=5.75, fontweight="bold", ha="center", va="center")
        ax_bg.text(box_x + 0.5 * box_w, by + 0.029, l2, color=SLATE, fontsize=5.05, ha="center", va="center")
        if idx < 2:
            ax_bg.annotate(
                "",
                xy=(box_x + 0.5 * box_w, by - 0.036),
                xytext=(box_x + 0.5 * box_w, by),
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.95, mutation_scale=7.5),
            )

    pill = FancyBboxPatch(
        (0.032, 0.048),
        0.251,
        0.044,
        boxstyle="round,pad=0.0,rounding_size=0.02",
        facecolor="#EEF2F7",
        edgecolor=TEAL,
        linewidth=0.85,
    )
    ax_bg.add_patch(pill)
    ax_bg.text(
        0.1575,
        0.070,
        "float64 / Arb-50 · Zero Filtering · Zero Clipping",
        color=TEAL,
        fontsize=5.2,
        fontweight="bold",
        ha="center",
        va="center",
    )

    # ------------------------------------------------------------------
    # CENTER PANEL: 2D Boussinesq Corridor + Adaptive-Lr Thermal Descent
    # ------------------------------------------------------------------
    ax_c = fig.add_axes([0.376, 0.125, 0.295, 0.705])
    ax_c.set_facecolor("#FFFFFF")
    for sp in ("top", "right"):
        ax_c.spines[sp].set_visible(False)

    ax_c.axhspan(0.25, 0.264, color="#FDECEC", alpha=0.85, zorder=0)
    ax_c.axhline(0.25, color=CRIMSON, ls="--", lw=1.05, zorder=2)
    ax_c.axhline(0.171200, color=SLATE, ls=":", lw=0.9, zorder=1)
    ax_c.text(0.025, 0.2545, r"Excluded $\alpha > 0.25$ ($c_l < 2$)", fontsize=5.45, color=CRIMSON, fontweight="bold")
    ax_c.text(0.015, 0.1745, r"Euler $\alpha_{\mathrm{inv}} = 0.171200$", fontsize=4.8, color=NAVY, va="bottom")

    ax_c.plot(m["tau_reg1"], m["alpha_reg1"], color=NAVY, lw=1.65, zorder=4, label=r"Regime I ($\kappa = 0$): Fold Ceiling")
    ax_c.plot([m["tau_fold"]], [m["alpha_fold"]], "*", color=CRIMSON, ms=5.8, zorder=6)
    ax_c.plot([1.0], [m["alpha_sb"]], "s", color=TEAL, ms=4.0, zorder=6)

    ax_c.plot(
        m["tau_reg2"],
        m["alpha_reg2"],
        "--",
        color=CRIMSON,
        lw=1.45,
        zorder=4,
        label=r"Regime II-A ($\mathrm{Pr}=1$, adaptive $L_r$)",
    )
    ax_c.plot(
        m["tau_nu0"],
        m["alpha_nu0"],
        "-.",
        color="#B45309",
        lw=1.25,
        zorder=4,
        label=r"Regime II-A ($\nu=0$, adaptive $L_r$)",
    )

    ax_c.annotate(
        "Isothermal Wall:\n" + r"$\phi_1^{-0.33}$ Spike (Obstruction)",
        xy=(0.015, 0.168),
        xytext=(0.03, 0.118),
        fontsize=4.95,
        color=BLACK,
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec="#C2410C", lw=0.72),
        arrowprops=dict(arrowstyle="->", color="#C2410C", lw=0.78),
        zorder=7,
    )

    ax_c.set_xlim(-0.02, 1.03)
    ax_c.set_ylim(0.078, 0.264)
    ax_c.set_xlabel(r"Compactified Dissipation $\tau = \hat{\nu}/(1+\hat{\nu})$ or $\hat{\kappa}/(1+\hat{\kappa})$", fontsize=5.65, labelpad=2.0)
    ax_c.set_ylabel(r"Scaling Exponent $\alpha = 1/(2 c_l)$", fontsize=6.0, labelpad=1.5)
    ax_c.tick_params(labelsize=5.25)
    ax_c.grid(True, ls=":", alpha=0.4)
    ax_c.legend(loc="upper left", bbox_to_anchor=(0.012, 0.918), fontsize=4.65, framealpha=0.95, edgecolor=CARD_EDGE)

    ax_ins = ax_c.inset_axes([0.39, 0.435, 0.58, 0.285])
    mask_z = m["tau_reg1"] >= 0.895
    ax_ins.plot(m["tau_reg1"][mask_z], m["alpha_reg1"][mask_z], color=NAVY, lw=1.25)
    ax_ins.plot([m["tau_reg1"][-1], 1.0], [m["alpha_reg1"][-1], m["alpha_sb"]], color=NAVY, lw=1.0, ls="-")
    ax_ins.plot([m["tau_fold"]], [m["alpha_fold"]], "*", color=CRIMSON, ms=5.6, zorder=6)
    ax_ins.plot([1.0], [m["alpha_sb"]], "s", color=TEAL, ms=3.8, zorder=6)
    ax_ins.axhline(m["alpha_fold"], color=CRIMSON, ls=":", lw=0.75, alpha=0.85)
    ax_ins.axhline(m["alpha_sb"], color=TEAL, ls=":", lw=0.75, alpha=0.85)

    xb = 0.922
    ax_ins.annotate(
        "",
        xy=(xb, m["alpha_fold"]),
        xytext=(xb, m["alpha_sb"]),
        arrowprops=dict(arrowstyle="<->", color=BLACK, lw=0.85, shrinkA=0.0, shrinkB=0.0),
    )
    ax_ins.plot([xb, m["tau_fold"]], [m["alpha_fold"], m["alpha_fold"]], color=CRIMSON, lw=0.5, ls="--", alpha=0.6)
    ax_ins.plot([xb, 1.0], [m["alpha_sb"], m["alpha_sb"]], color=TEAL, lw=0.5, ls="--", alpha=0.6)
    ax_ins.text(0.904, 0.1721506, r"Bistable $\Delta\alpha = 5.62\times 10^{-6}$", fontsize=4.6, color=BLACK, fontweight="bold", va="top")
    ax_ins.text(0.966, 0.1721460, r"$\tau_*=0.9660$", fontsize=4.4, color=CRIMSON, ha="center", va="bottom")
    ax_ins.text(0.996, 0.1721362, r"$\alpha_{\mathrm{SB}}$", fontsize=4.5, color=TEAL, ha="right", va="top")
    ax_ins.set_xlim(0.90, 1.006)
    ax_ins.set_ylim(0.172131, 0.172152)
    ax_ins.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax_ins.set_yticks([0.172135, 0.172145])
    ax_ins.set_yticklabels(["0.172135", "0.172145"])
    ax_ins.tick_params(labelsize=4.3, pad=1.2)
    ax_ins.set_title(r"Fold Ceiling & $\tau=1$ Bistable Band", fontsize=4.8, pad=2.0)

    # ------------------------------------------------------------------
    # RIGHT PANEL: Card A (2D L2_w CAP), Card B (Bistable Separatrix), Card C (3D Contrast)
    # ------------------------------------------------------------------
    ax_r1 = fig.add_axes([0.746, 0.625, 0.222, 0.195])
    ax_r1.set_facecolor("#FFFFFF")
    for sp in ("top", "right"):
        ax_r1.spines[sp].set_visible(False)

    cats = ["Euler", "Visc.", "SB"]
    keys = ["euler", "viscous", "stokes"]
    crude_v = [m["cap_bars"][k][0] for k in keys]
    dir_v = [m["cap_bars"][k][1] for k in keys]
    xp = np.arange(3)
    bw = 0.34
    ax_r1.bar(xp - 0.5 * bw, crude_v, width=bw, color="#CBD5E1", edgecolor=SLATE, lw=0.6, label=r"Crude $\kappa_{\mathrm{crude}}$")
    ax_r1.bar(xp + 0.5 * bw, dir_v, width=bw, color=NAVY, edgecolor=BLACK, lw=0.6, label=r"Direct $\kappa_{\mathrm{dir}}$")
    ax_r1.axhline(1.0, color=CRIMSON, ls="--", lw=0.9)
    ax_r1.text(2.42, 1.7, r"$\kappa=1$", color=CRIMSON, fontsize=4.5, ha="right", fontweight="bold")
    for xi, dv in zip(xp, dir_v):
        y_lbl = dv * 1.90 if dv < 0.01 else dv * 1.55
        ax_r1.text(
            xi + 0.5 * bw,
            y_lbl,
            f"{dv:.1e}".replace("e-0", "e-"),
            fontsize=4.15,
            ha="center",
            va="bottom",
            color=TEAL,
            fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.04", fc="#FFFFFF", ec="none", alpha=0.88),
        )
    ax_r1.set_yscale("log")
    ax_r1.set_ylim(5e-4, 6e5)
    ax_r1.set_xticks(xp)
    ax_r1.set_xticklabels(cats, fontsize=5.1)
    ax_r1.tick_params(axis="y", labelsize=4.6, pad=1.0)
    ax_r1.set_title(r"2D $L^2_w$ Core CAP ($96\times 68$; $\leq 1.26\times 10^6\times$ drop)", fontsize=4.85, fontweight="bold", pad=2.5)
    ax_r1.legend(loc="upper left", fontsize=4.35, ncol=2, framealpha=0.92, handlelength=1.0)

    # Card B (Middle): Bistable Separatrix & Basin Boundary (replaces 1D gCLM card!)
    cb = FancyBboxPatch(
        (0.714, 0.355),
        0.258,
        0.215,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        facecolor=LIGHT_BG,
        edgecolor=TEAL,
        linewidth=0.85,
    )
    ax_bg.add_patch(cb)
    ax_bg.text(0.843, 0.542, "Bistable Separatrix Dynamics", color=BLACK, fontsize=5.9, fontweight="bold", ha="center", va="center")
    ax_bg.text(
        0.843,
        0.488,
        rf"$U_{{\mathrm{{upper}}}}$ ($M=1$) $\to$ $U_{{\mathrm{{lower}}}}$ ($M=0$) vs. $\tau\!\to\!1$",
        color=NAVY,
        fontsize=5.05,
        ha="center",
        va="center",
    )
    badge = FancyBboxPatch(
        (0.726, 0.380),
        0.234,
        0.076,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        facecolor="#E6F4F1",
        edgecolor=TEAL,
        linewidth=0.8,
    )
    ax_bg.add_patch(badge)
    ax_bg.text(
        0.843,
        0.418,
        rf"$\tau_{{\mathrm{{low}}}}={m['tau_low']:.4f},\;\tau_{{\mathrm{{up}}}}={m['tau_up']:.4f}\;\;|\;\;\Delta t/2: {m['dt_rel']:.1e}$",
        color=TEAL,
        fontsize=4.65,
        fontweight="bold",
        ha="center",
        va="center",
    )

    # Card C (Bottom): 3D Axisymmetric Contrast
    cc = FancyBboxPatch(
        (0.714, 0.052),
        0.258,
        0.275,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        facecolor="#FFFFFF",
        edgecolor=CARD_EDGE,
        linewidth=0.85,
    )
    ax_bg.add_patch(cc)
    ax_bg.text(0.843, 0.304, "3D Axisymmetric Geometric Contrast", color=BLACK, fontsize=5.85, fontweight="bold", ha="center", va="center")

    ax_s1 = fig.add_axes([0.724, 0.068, 0.115, 0.205])
    ax_s1.set_xlim(-1.1, 1.1)
    ax_s1.set_ylim(-1.15, 1.05)
    ax_s1.set_aspect("equal")
    ax_s1.axis("off")
    th = np.linspace(0, 2 * np.pi, 100)
    ax_s1.plot(0.28 * np.cos(th), 0.22 * np.sin(th) + 0.15, color=SLATE, lw=0.8, ls=":")
    ax_s1.plot(0.68 * np.cos(th), 0.52 * np.sin(th) + 0.15, color=CRIMSON, lw=1.25)
    ax_s1.annotate("", xy=(0.74, 0.15), xytext=(0.30, 0.15), arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9))
    ax_s1.annotate("", xy=(-0.74, 0.15), xytext=(-0.30, 0.15), arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9))
    ax_s1.text(
        0.0,
        -0.78,
        f"Free Space ($\\mathbb{{R}}^3$):\nBroadening, {m['n_3d_roots']}/{m['n_3d_searches']} Roots",
        fontsize=4.75,
        color=CRIMSON,
        ha="center",
        va="center",
        fontweight="bold",
    )

    ax_s2 = fig.add_axes([0.848, 0.068, 0.115, 0.205])
    ax_s2.set_xlim(-0.05, 1.05)
    ax_s2.set_ylim(-0.35, 1.05)
    ax_s2.axis("off")
    xx = np.linspace(0.05, 0.95, 50)
    ax_s2.plot([0.05, 0.95], [0.55, 0.35], color=NAVY, lw=0.9, ls="--")
    ax_s2.plot(xx, 0.32 + 0.55 * (xx**3), color=TEAL, lw=1.35)
    ax_s2.plot([0.95], [0.32 + 0.55 * (0.95**3)], "*", color=TEAL, ms=5.0)
    ax_s2.plot([0.95, 0.95], [0.05, 0.92], color=SLATE, lw=0.7, ls=":")
    ax_s2.text(
        0.50,
        -0.16,
        r"Cylinder ($\varepsilon > 0$):" + "\n" + r"Ceiling $\to \tau = 1$",
        fontsize=4.75,
        color=TEAL,
        ha="center",
        va="center",
        fontweight="bold",
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    MS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    shutil.copy2(OUT_PDF, MS_FIG_DIR / OUT_PDF.name)
    shutil.copy2(OUT_PNG, MS_FIG_DIR / OUT_PNG.name)
    return OUT_PDF, OUT_PNG


if __name__ == "__main__":
    pdf_p, png_p = generate_graphical_abstract()
    print(f"Generated: {pdf_p}, {png_p}")
