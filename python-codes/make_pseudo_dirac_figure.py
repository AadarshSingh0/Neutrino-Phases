"""Reproduce the two-pair pseudo-Dirac figure (fig:pd_interference).

Run from any directory: python scripts/make_pseudo_dirac_figure.py
Requires NumPy and Matplotlib. This is a splitting scan at fixed L/E,
not a propagation trajectory or a detector sensitivity forecast.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mma_style as M
M.apply()

weights = np.array([0.7, 0.3])
chi = np.pi / 3
x = np.linspace(0, np.pi, 2001)
reference = weights[0] + weights[1] * np.exp(-1j * chi)
universal = reference * np.cos(x)
unequal = weights[0] * np.cos(x) + weights[1] * np.exp(-1j * chi) * np.cos(2*x)
col_u, col_n, col_ref = M.ORANGE, M.BLUE, M.GREY
mid = weights[1] * np.exp(-1j * chi) * (-1)

fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.9))
fig.subplots_adjust(left=0.075, right=0.985, top=0.96, bottom=0.16, wspace=0.26)
a.axhline(0, color="#d2d2d2", lw=0.8, zorder=0)
a.axvline(0, color="#d2d2d2", lw=0.8, zorder=0)
a.plot(universal.real, universal.imag, color=col_u, ls=M.DASHED, label="Universal splitting")
a.plot(unequal.real, unequal.imag, color=col_n, label="Unequal splittings")
a.plot([0, reference.real], [0, reference.imag], color=col_ref, lw=1.0,
       marker="o", markevery=[1], ms=6, label="No splitting")
a.plot([0, mid.real], [0, mid.imag], color=col_n, lw=1.0)
a.text(reference.real, reference.imag - 0.15, r"$B_0$", ha="center", color=col_ref, fontsize=12)
a.plot(mid.real, mid.imag, "o", color=col_n, ms=6)
a.text(mid.real - 0.05, mid.imag + 0.08, r"$x=\pi/2$", ha="right", color=col_n, fontsize=11.5)
a.plot(0, 0, "o", mfc="white", mec=col_u, mew=1.5, ms=6)
# Arrow along the unequal locus, in the direction of increasing x.
j = 1500
a.annotate("", xy=(unequal[j+40].real, unequal[j+40].imag),
           xytext=(unequal[j-40].real, unequal[j-40].imag),
           arrowprops={"arrowstyle": "-|>", "color": col_n, "lw": 1.6})
a.set(xlim=(-1.0, 1.0), ylim=(-0.75, 0.75),
      xlabel=r"$\mathrm{Re}\,B$", ylabel=r"$\mathrm{Im}\,B$")
a.set_aspect("equal", adjustable="box")
a.set_xticks([-1.0, -0.5, 0, 0.5, 1.0])
a.set_yticks([-0.6, -0.3, 0, 0.3, 0.6])
h, l = a.get_legend_handles_labels()
a.legend([h[2], h[0], h[1]], [l[2], l[0], l[1]], loc="lower left",
         handlelength=2.2, borderaxespad=0.3, fontsize=11)

b.axhline(abs(reference)**2, color=col_ref, ls=M.DOTTED, lw=1.5, label="No splitting")
b.plot(x/np.pi, abs(universal)**2, color=col_u, ls=M.DASHED, label="Universal splitting")
b.plot(x/np.pi, abs(unequal)**2, color=col_n, label="Unequal splittings")
b.plot(0.5, abs(mid)**2, "o", color=col_n, ms=6)
b.plot(0.5, 0, "o", mfc="white", mec=col_u, mew=1.5, ms=6)
b.set(xlim=(0, 1), ylim=(-0.03, 1.25), xlabel=r"$x/\pi$",
      ylabel=r"$P_{\alpha\alpha}=|B|^2$")
b.set_xticks([0, 0.25, 0.5, 0.75, 1])
b.set_xticklabels(["0", "1/4", "1/2", "3/4", "1"])
b.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
b.legend(loc="upper center")
fig.savefig(OUT / "pseudo_dirac_interference.pdf")
fig.savefig(OUT / "pseudo_dirac_interference.png", dpi=220)
plt.close(fig)

# Independent four-state sum and active-inclusive probability check.
phases = np.array([0.0, chi])
pair_phases = np.stack([x, 2*x], axis=1)
direct = np.sum(weights[None, :] / 2 * (
    np.exp(-1j*(phases[None, :] + pair_phases)) +
    np.exp(-1j*(phases[None, :] - pair_phases))), axis=1)
mixing = np.array([[np.sqrt(0.7), np.sqrt(0.3)],
                   [-np.sqrt(0.3), np.sqrt(0.7)]])
propagators = np.exp(-1j*phases[None, :]) * np.cos(pair_phases)
amplitudes = np.einsum("bi,i,ni->nb", mixing, mixing[0], propagators)
active_probability = np.sum(abs(amplitudes)**2, axis=1)
active_identity = np.sum(weights[None, :] * np.cos(pair_phases)**2, axis=1)

# A physical realization of the same ordinary phase modulo 2*pi exists
# with positive masses squared and a strong pseudo-Dirac hierarchy.
ordinary_cycles = 1_000_000
mass2 = np.array([0.01, 0.0125])  # eV^2
q = (chi + 2*np.pi*ordinary_cycles) / (mass2[1]-mass2[0])  # L/(2E)
delta_mass2 = 2 * pair_phases / q
pair_mass2 = np.stack([mass2[None, :] - delta_mass2/2,
                      mass2[None, :] + delta_mass2/2], axis=2)
paired_moment = np.sum(weights[None, :] * np.mean(pair_mass2, axis=2), axis=1)
reference_moment = float(weights @ mass2)

# Verify Gaussian L/E averaging against quadrature for the new response equation.
nodes, gh_weights = np.polynomial.hermite.hermgauss(64)
xi, r, coherence = 1.0, 0.03, 0.8
averaged_quadrature = float(np.sum(gh_weights * (
    1 + coherence * np.cos(2*xi*(1 + np.sqrt(2)*r*nodes))) / 2) / np.sqrt(np.pi))
averaged_analytic = float((1 + coherence*np.exp(-2*r*r*xi*xi)*np.cos(2*xi))/2)
checks = {
    "purpose": "Analytic illustration, not an experimental forecast",
    "reference_probability": float(abs(reference)**2),
    "unequal_probability_at_pi_over_2": float(abs(mid)**2),
    "unequal_total_phase_shift_at_pi_over_2_rad": float(np.angle(mid/reference)),
    "universal_overlap_at_pi_over_2_abs": float(abs(reference*np.cos(np.pi/2))),
    "minimum_unequal_overlap_abs_on_scan": float(np.min(abs(unequal))),
    "four_state_overlap_max_residual": float(np.max(abs(direct-unequal))),
    "active_probability_identity_max_residual": float(np.max(abs(active_probability-active_identity))),
    "mass_moment_max_residual_eV2": float(np.max(abs(paired_moment-reference_moment))),
    "minimum_physical_pair_mass_squared_eV2": float(np.min(pair_mass2)),
    "maximum_delta_m2_over_m2": float(np.max(abs(delta_mass2)/mass2)),
    "maximum_delta_m2_over_ordinary_delta_m2": float(np.max(abs(delta_mass2))/(mass2[1]-mass2[0])),
    "gaussian_pair_average_quadrature_residual": abs(averaged_quadrature-averaged_analytic),
    "damping_at_xi_1_and_r_0p03": float(np.exp(-2*r*r*xi*xi)),
}
assert checks["four_state_overlap_max_residual"] < 1e-12
assert checks["active_probability_identity_max_residual"] < 1e-12
assert checks["mass_moment_max_residual_eV2"] < 1e-14
assert checks["minimum_physical_pair_mass_squared_eV2"] > 0
assert checks["maximum_delta_m2_over_ordinary_delta_m2"] < 1e-5
assert checks["gaussian_pair_average_quadrature_residual"] < 1e-12
assert np.all((active_probability >= -1e-12) & (active_probability <= 1+1e-12))
(ROOT / "scripts" / "pseudo_dirac_checks.json").write_text(
    json.dumps(checks, indent=2) + "\n")
print(json.dumps(checks, indent=2))
