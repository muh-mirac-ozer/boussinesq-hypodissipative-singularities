"""Generate Figure 3: Regime I bistable separatrix dynamics and Regime II-A adaptive-Lr refinement."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_PDF = PROJECT_ROOT / "figures/fig03_bistable_separatrix_and_adaptive_regime2a.pdf"
FIG_PNG = PROJECT_ROOT / "figures/fig03_bistable_separatrix_and_adaptive_regime2a.png"

NAVY = "#1B365D"
CRIMSON = "#9B2226"
TEAL = "#1D6F63"
AMBER = "#B45309"
SLATE = "#5A6577"
PURPLE = "#5B21B6"


def plot_bistable_and_adaptive(
    j8: dict | None = None,
    z8: np.lib.npyio.NpzFile | None = None,
    j9: dict | None = None,
    z9: np.lib.npyio.NpzFile | None = None,
) -> tuple[Path, Path]:
    """Produce 4-panel Figure 3 from verified Exp 08 and Exp 09 data files."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 300,
        }
    )

    if j8 is None:
        j8 = json.loads((PROJECT_ROOT / "data/exp08_2d_bistable_separatrix.json").read_text(encoding="utf-8"))
    if j9 is None:
        j9 = json.loads((PROJECT_ROOT / "data/exp09_2d_regime2a_adaptive_Lr.json").read_text(encoding="utf-8"))

    close_z8 = z8 is None
    close_z9 = z9 is None
    if z8 is None:
        z8 = np.load(PROJECT_ROOT / "data/exp08_2d_bistable_separatrix.npz")
    if z9 is None:
        z9 = np.load(PROJECT_ROOT / "data/exp09_2d_regime2a_adaptive_Lr.npz")

    try:
        g = j8["grids"]["g48x32_L20"]
        tau_up = float(g["dyn_gauge"]["upper_tau_eff"])
        tau_low = float(g["dyn_gauge"]["lower_tau_eff"])
        alpha_bi = float(g["pair"]["alpha_bi"])
        dt_chk = g["dt_convergence_full_trajectory"]
        imex_chk = g["imex_ars222_crosscheck"]

        fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))
        fig.subplots_adjust(wspace=0.28, hspace=0.33, left=0.08, right=0.97, top=0.94, bottom=0.08)

        # ------------------------------------------------------------------
        # Panel (a): Bistable separatrix tau_eff(s) trajectories
        # ------------------------------------------------------------------
        ax = axes[0, 0]
        traj_specs = [
            ("upper_eps_m1.0em03", r"$\varepsilon = -10^{-3}$ (to lower)", NAVY, "-", 1.7),
            ("upper_eps_m5.0em04", r"$\varepsilon = -5\times 10^{-4}$ (to lower)", "#3B82F6", "--", 1.5),
            ("upper_eps_p0.0ep00", r"$\varepsilon = 0$ (saddle $U_{\mathrm{upper}}$)", "#111111", ":", 1.6),
            ("upper_eps_p5.0em04", r"$\varepsilon = +5\times 10^{-4}$ (to $\tau\!\to\!1$)", AMBER, "--", 1.5),
            ("upper_eps_p1.0em03", r"$\varepsilon = +10^{-3}$ (to $\tau\!\to\!1$)", CRIMSON, "-", 1.7),
            ("control_lower_p1e-3", r"Control: $U_{\mathrm{lower}}+10^{-3}v_{\mathrm{dil}}$", TEAL, "-.", 1.5),
        ]
        for key, label, col, ls, lw in traj_specs:
            s = z8[f"g48x32_L20_{key}_s"] / 1.0e5
            te = z8[f"g48x32_L20_{key}_tau_eff"]
            ax.plot(s, te, color=col, linestyle=ls, linewidth=lw, label=label)

        ax.axhline(tau_up, color="#111111", lw=0.7, ls=":", alpha=0.45)
        ax.axhline(tau_low, color=TEAL, lw=0.7, ls=":", alpha=0.55)
        ax.set_xlim(-0.08, 3.05)
        ax.set_ylim(0.938, 1.003)
        ax.set_xlabel(r"Dynamic-rescaling time $s \times 10^{-5}$", fontsize=9.8)
        ax.set_ylabel(r"Effective dissipation $\tau_{\mathrm{eff}}(s)$", fontsize=9.8)
        ax.set_title(
            rf"(a) Bistable Separatrix at $\alpha_{{\mathrm{{bi}}}} = {alpha_bi:.6f}$ ($48\times 32$)",
            fontsize=10.3,
            fontweight="bold",
            pad=6,
        )
        ax.grid(True, ls=":", alpha=0.45)
        ax.legend(loc="lower right", fontsize=7.6, framealpha=0.94, edgecolor="#CBD5E1")
        ax.text(
            0.03,
            0.94,
            r"$U_{\mathrm{upper}}$: $M_{\mathrm{phys}}=1$, $\lambda_{\mathrm{dil}}=+2.22\times 10^{-5}$"
            "\n"
            r"$U_{\mathrm{lower}}$: $M_{\mathrm{phys}}=0$, $\lambda_{\mathrm{slow}}=-7.89\times 10^{-5}$",
            transform=ax.transAxes,
            fontsize=7.3,
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1", lw=0.7),
        )

        # ------------------------------------------------------------------
        # Panel (b): Distance ||U(s) - U_lower||_inf (log scale)
        # ------------------------------------------------------------------
        ax = axes[0, 1]
        for key, label, col, ls, lw in traj_specs:
            s = z8[f"g48x32_L20_{key}_s"] / 1.0e5
            dl = np.maximum(z8[f"g48x32_L20_{key}_dist_lower"], 1.0e-9)
            ax.semilogy(s, dl, color=col, linestyle=ls, linewidth=lw, label=label)

        ax.set_xlim(-0.08, 3.05)
        ax.set_ylim(5.0e-7, 1.5e-1)
        ax.set_xlabel(r"Dynamic-rescaling time $s \times 10^{-5}$", fontsize=9.8)
        ax.set_ylabel(r"$\|U(s) - U_{\mathrm{lower}}\|_\infty$", fontsize=9.8)
        ax.set_title(
            r"(b) Basin Relaxation to $U_{\mathrm{lower}}$ vs. Departure",
            fontsize=10.3,
            fontweight="bold",
            pad=6,
        )
        ax.grid(True, which="both", ls=":", alpha=0.4)
        u_rel = float(dt_chk["U_final_rel_inf"])
        te_dif = float(dt_chk["tau_eff_diff"])
        imex_ord = float(imex_chk["convergence_ratio"])
        ax.text(
            0.03,
            0.06,
            rf"Step-halving ($\Delta t$ vs $\Delta t/2$):"
            "\n"
            rf"  rel. $\|U\|_\infty$ diff $= {u_rel:.2e}$"
            "\n"
            rf"  $|\Delta\tau_{{\mathrm{{eff}}}}| = {te_dif:.2e}$"
            "\n"
            rf"IMEX ARS(2,2,2) check: ratio $= {imex_ord:.2f}$",
            transform=ax.transAxes,
            fontsize=7.3,
            va="bottom",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1", lw=0.7),
        )
        # Note stationary U_upper extends to s = 13.5e5
        ax.text(
            0.97,
            0.94,
            r"$U_{\mathrm{upper}}$ stationary to $s = 1.35\times 10^6$",
            transform=ax.transAxes,
            fontsize=7.3,
            va="top",
            ha="right",
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec="#FDBA74", lw=0.65),
        )

        # ------------------------------------------------------------------
        # Panel (c): Adaptive-Lr Regime II-A alpha(kappa_hat)
        # ------------------------------------------------------------------
        ax = axes[1, 0]
        b_specs = [
            ("pr1_g48x32", r"$\mathrm{Pr}=1$, $48\times 32$ ($\beta=2$)", "#3B82F6", "--", "o", 3.2),
            ("pr1_g64x48", r"$\mathrm{Pr}=1$, $64\times 48$ ($\beta=2$)", NAVY, "-", "s", 3.4),
            ("nu0_g48x32", r"$\nu=0$, $48\times 32$ ($\beta=2$)", "#F59E0B", "--", "^", 3.2),
            ("nu0_g64x48", r"$\nu=0$, $64\times 48$ ($\beta=2$)", CRIMSON, "-", "d", 3.4),
        ]
        for key, label, col, ls, mk, ms in b_specs:
            kk = z9[f"{key}_kappa"]
            aa = z9[f"{key}_alpha"]
            ax.plot(kk, aa, color=col, linestyle=ls, marker=mk, markersize=ms, linewidth=1.5, label=label)

        # Mark L_r handoff positions for Pr=1 64x48
        handoffs_pr1 = j9["branches"]["pr1_g64x48"]["handoffs"]
        for idx, h in enumerate(handoffs_pr1):
            kh = float(h["kappa_hat"])
            lr_new = int(round(float(h["L_r_new"])))
            ax.axvline(kh, color=SLATE, lw=0.8, ls=":", alpha=0.65)
            ax.text(
                kh + 0.08,
                0.168 - idx * 0.0085,
                rf"$L_r\!\to\!{lr_new}$",
                fontsize=6.9,
                color=SLATE,
                va="top",
            )

        ax.axhline(0.171200, color="#64748B", lw=0.8, ls="--", alpha=0.55)
        ax.set_xlim(-0.2, 10.3)
        ax.set_ylim(0.078, 0.178)
        ax.set_xlabel(r"Thermal dissipation $\hat{\kappa}$", fontsize=9.8)
        ax.set_ylabel(r"Scaling exponent $\alpha = 1/(2c_l)$", fontsize=9.8)
        ax.set_title(
            r"(c) Adaptive-$L_r$ Regime II-A Continuation ($\hat{\kappa}\in[0,10]$)",
            fontsize=10.3,
            fontweight="bold",
            pad=6,
        )
        ax.grid(True, ls=":", alpha=0.45)
        ax.legend(loc="upper right", fontsize=7.6, framealpha=0.94, edgecolor="#CBD5E1")
        ax.text(
            0.03,
            0.06,
            r"$\mathrm{Pr}=1$ rebound: $+2.35\times 10^{-3}$ ($48\times 32$)"
            "\n"
            r"$\to +5.48\times 10^{-5}$ ($64\times 48$, $43\times$ smaller)"
            "\n"
            r"$\nu=0$ monotonic; max diff $1.29\%$",
            transform=ax.transAxes,
            fontsize=7.15,
            va="bottom",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1", lw=0.7),
        )

        # ------------------------------------------------------------------
        # Panel (d): Adaptive-Lr interior scaled PDE residual & L_r(kappa_hat)
        # ------------------------------------------------------------------
        ax = axes[1, 1]
        for key, label, col, ls, mk, ms in b_specs:
            kk = z9[f"{key}_kappa"]
            isc = np.maximum(z9[f"{key}_int_sc"], 1.0e-15)
            ax.semilogy(kk, isc, color=col, linestyle=ls, marker=mk, markersize=ms, linewidth=1.45, label=label)

        ax.set_xlim(-0.2, 10.3)
        ax.set_ylim(1.0e-6, 1.5e2)
        ax.set_xlabel(r"Thermal dissipation $\hat{\kappa}$", fontsize=9.8)
        ax.set_ylabel(r"Scaled interior residual ($\phi \geq 0.08$)", fontsize=9.8)
        ax.set_title(
            r"(d) Interior Residual Refinement & $L_r(\hat{\kappa})$ Scaling",
            fontsize=10.3,
            fontweight="bold",
            pad=6,
        )
        ax.grid(True, which="both", ls=":", alpha=0.4)

        # Secondary axis showing adaptive L_r(kappa_hat) staircase
        ax2 = ax.twinx()
        kk_lr = z9["pr1_g64x48_kappa"]
        lr_vals = z9["pr1_g64x48_Lr"]
        ax2.step(kk_lr, lr_vals, where="post", color=TEAL, lw=1.25, ls="-.", alpha=0.78, label=r"$L_r(\hat{\kappa})$ ($64\times 48$)")
        ax2.set_ylabel(r"Adaptive radial scale $L_r$", fontsize=9.3, color=TEAL)
        ax2.tick_params(axis="y", colors=TEAL, labelsize=8.4)
        ax2.set_ylim(0, 145)

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(
            lines1 + lines2,
            labels1 + labels2,
            loc="lower right",
            fontsize=7.0,
            ncol=1,
            framealpha=0.94,
            edgecolor="#CBD5E1",
        )

        FIG_PDF.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_PDF, bbox_inches="tight", pad_inches=0.06)
        fig.savefig(FIG_PNG, dpi=300, bbox_inches="tight", pad_inches=0.06)
        plt.close(fig)
    finally:
        if close_z8:
            z8.close()
        if close_z9:
            z9.close()

    return FIG_PDF, FIG_PNG


if __name__ == "__main__":
    p, q = plot_bistable_and_adaptive()
    print(f"Generated: {p}, {q}")
