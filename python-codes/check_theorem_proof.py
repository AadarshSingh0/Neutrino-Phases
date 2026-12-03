"""Step-by-step numerical audit of the small-mixing theorem and its proof (appendix B).

Random complex unitary (3+n)x(3+n) mixing matrices, n = 1 to 20, with light-new mixing of
tunable size, random energies and times. Every equality and inequality used
in the statement and proof is checked separately.
"""
import numpy as np
from scipy.linalg import expm, sqrtm

rng = np.random.default_rng(7)
worst = {}

def upd(key, val):
    worst[key] = max(worst.get(key, -np.inf), val)

def random_unitary(d, light_heavy_scale):
    g = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    g = (g - g.conj().T) / 2                     # anti-Hermitian
    g[:3, 3:] *= light_heavy_scale
    g[3:, :3] *= light_heavy_scale
    return expm(g)

def trace_norm(m):
    return np.sum(np.abs(np.linalg.eigvalsh((m + m.conj().T) / 2)))

ntrial = 3000
for trial in range(ntrial):
    n = int(rng.integers(1, 21))
    d = 3 + n
    U = random_unitary(d, rng.uniform(0.0, 0.6))
    N, Uh = U[:3, :3], U[:3, 3:]
    W = Uh @ Uh.conj().T
    s = np.real(np.diag(W))
    smax = np.linalg.norm(W, 2)
    if smax >= 0.95:
        continue
    upd("unitarity NN^dag+W-1", np.abs(N @ N.conj().T + W - np.eye(3)).max())
    upd("s_alpha - s_max (<=0)", s.max() - smax)
    upd("s_max - sum s (<=0)", smax - s.sum())
    # polar decomposition
    S = sqrtm(np.eye(3) - W)
    eta = np.eye(3) - S
    V = np.linalg.solve(S, N)
    upd("V unitary", np.abs(V @ V.conj().T - np.eye(3)).max())
    h = np.linalg.norm(eta, 2)
    upd("h - (1-sqrt(1-smax))", abs(h - (1 - np.sqrt(1 - smax))))
    upd("||1-eta|| - 1 (<=0)", np.linalg.norm(S, 2) - 1)
    E = rng.uniform(0, 1, size=d) * 10 ** rng.uniform(0, 4)
    for t in rng.uniform(0, 50, size=4):
        ph = np.exp(-1j * E * t)
        # Statement 1: |<chi|nu>|^2 = 1 - s_alpha at all times
        for a in range(3):
            nu = U[a].conj() * ph                          # components of |nu_a(t)>
            chi = np.zeros(d, complex); chi[:3] = nu[:3] / np.sqrt(1 - s[a])
            upd("stmt1 |<chi|nu>|^2-(1-s)", abs(abs(np.vdot(chi, nu))**2 - (1 - s[a])))
            # extra: overlap with the V-model state is time independent and >= 1-s
            nuV = np.zeros(d, complex); nuV[:3] = V[a].conj() * ph[:3]
            ov = abs(np.vdot(nuV, nu))
            upd("V-overlap vs (1-eta)_aa", abs(ov - np.real(S[a, a])))
            upd("(1-s_a) - V-overlap (<=0)", (1 - s[a]) - ov)
        # Statement 2 and its proof chain
        A = U[:3] @ np.diag(ph) @ U[:3].conj().T             # A[b,a] amplitude a->b
        X = V @ np.diag(ph[:3]) @ V.conj().T
        Ah = Uh @ np.diag(ph[3:]) @ Uh.conj().T
        upd("proof identity A=(1-eta)X(1-eta)+Ah", np.abs(A - (S @ X @ S + Ah)).max())
        upd("light-block identity", np.abs(S @ X @ S - X - (-eta @ X @ S - X @ eta)).max())
        upd("||SXS-X|| - 2h (<=0)", np.linalg.norm(S @ X @ S - X, 2) - 2 * h)
        CS = np.sqrt(np.outer(s, s))
        upd("|Ah|-sqrt(s s) (<=0)", (np.abs(Ah) - CS).max())
        upd("|A-X| - (2h+sqrt(ss)) (<=0)", (np.abs(A - X) - (2 * h + CS)).max())
        upd("|A|-1 (<=0)", np.abs(A).max() - 1)
        dP = np.abs(np.abs(A)**2 - np.abs(X)**2)
        upd("|dP| - 2(2h+sqrt(ss)) (<=0)", (dP - 2 * (2 * h + CS)).max())
        upd("ratio bound/(4 s_max) max", (2 * (2 * h + CS)).max() / (4 * smax) if smax > 0 else 0)
        upd("ratio |dP|/(4 s_max) max", dP.max() / (4 * smax) if smax > 0 else 0)
    # Statement 3: Helstrom, single copy and N copies (small dims only)
    if d <= 5:
        for a in range(3):
            nu = U[a].conj()
            chi = np.zeros(d, complex); chi[:3] = nu[:3] / np.sqrt(1 - s[a])
            for Nc in (1, 2, 3):
                psi, phi = nu, chi
                for _ in range(Nc - 1):
                    psi, phi = np.kron(psi, nu), np.kron(phi, chi)
                rho, sig = np.outer(psi, psi.conj()), np.outer(phi, phi.conj())
                p_opt = 0.5 * (1 + 0.5 * trace_norm(rho - sig))
                p_formula = 0.5 * (1 + np.sqrt(1 - (1 - s[a])**Nc))
                upd("stmt3 Helstrom vs formula", abs(p_opt - p_formula))

for k, v in worst.items():
    print(f"{k:42s} {v: .3e}")
