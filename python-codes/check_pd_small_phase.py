"""Check of eq. (pd_small_phase) for the parameters of fig. (pd_propagation).

Muon row, measured mixing, only the third pair split (illustrative
delta m_3^2 = 1e-4 eV^2), xi_3 <= 0.1. Compares the exact phase shift
arg(B_pD/B_SM) and probability ratio |B_pD/B_SM|^2 with -Im Z/2 and 1 - Re Z.
"""
import json
import numpy as np

C = 2.534
S12, S13, S23 = 0.307, 0.022, 0.55
DELTA = np.radians(195.0)
M2 = np.array([0.0, 7.42e-5, 2.51e-3])
DM2 = np.array([0.0, 0.0, 1.0e-4])
s12, s13, s23 = np.sqrt([S12, S13, S23]); c12, c13, c23 = np.sqrt([1-S12, 1-S13, 1-S23])
e = np.exp(1j*DELTA)
U = np.array([[c12*c13, s12*c13, s13/e],
              [-s12*c23-c12*s23*s13*e, c12*c23-s12*s23*s13*e, s23*c13],
              [s12*s23-c12*c23*s13*e, -c12*s23-s12*c23*s13*e, c23*c13]])
A = np.abs(U)**2
xi_max = 0.1
q = np.linspace(0, xi_max/(0.5*C*DM2[2]), 400001)
ph = np.exp(-1j*C*np.outer(q, M2))
xi = 0.5*C*np.outer(q, DM2)
out = {}
for name, row in (("e", 0), ("mu", 1), ("tau", 2)):
    bsm = ph @ A[row]; bpd = (ph*np.cos(xi)) @ A[row]
    r = bpd/bsm
    Z = (ph*xi**2) @ A[row] / bsm
    dphi = np.angle(r)
    out[name] = {
        "max_abs_Z": float(np.max(np.abs(Z))),
        "max_err_phase_rad": float(np.max(np.abs(dphi - (-0.5*Z.imag)))),
        "max_err_prob_ratio": float(np.max(np.abs(np.abs(r)**2 - (1 - Z.real)))),
        "max_abs_phase_shift_rad": float(np.max(np.abs(dphi))),
        "max_abs_prob_ratio_minus_1": float(np.max(np.abs(np.abs(r)**2 - 1))),
        "min_abs_B_SM": float(np.min(np.abs(bsm))),
    }
# Scaling of the remainders with xi_max (should be ~xi^4).
sc = []
for xm in (0.2, 0.1, 0.05):
    qq = np.linspace(0, xm/(0.5*C*DM2[2]), 200001)
    p2 = np.exp(-1j*C*np.outer(qq, M2)); x2 = 0.5*C*np.outer(qq, DM2)
    bsm = p2 @ A[1]; bpd = (p2*np.cos(x2)) @ A[1]; Z = (p2*x2**2) @ A[1]/bsm; r = bpd/bsm
    sc.append([xm, float(np.max(np.abs(np.angle(r)+0.5*Z.imag))), float(np.max(np.abs(np.abs(r)**2-1+Z.real)))])
out["remainder_scaling_mu_[xi_max, phase_err, prob_err]"] = sc
out["a_mu3"] = float(A[1, 2]); out["overlap_SM_pD_at_xi3_pi2_mu"] = float(A[1, 0] + A[1, 1])
print(json.dumps(out, indent=1))
