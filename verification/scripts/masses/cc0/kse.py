"""kse.py -- integrability of the eleven-dimensional Killing spinor equation (Euclidean, complex G) at a point.

D_a = nabla_a + Omega_a,  Omega_a = k (Gamma_a^{bcde} - 8 delta_a^b Gamma^{cde}) G_bcde,  k = kappa/288.
[D_a, D_b] = sR/4 R_{cdab} Gamma^{cd} + (nabla_a Omega_b - nabla_b Omega_a) + [Omega_a, Omega_b];  the common kernel of the
55 matrices bounds the number of Killing spinors from above.  sR and kappa are calibrated on AdS4 x S7 (32 spinors).
Euclidean gammas: hermitian, Gamma_1..Gamma_10 from Pauli products, Gamma_11 = i Gamma_1...Gamma_10 * rep (rep = +-1).
"""
import itertools

import numpy as np

s1 = np.array([[0, 1], [1, 0]], complex)
s2 = np.array([[0, -1j], [1j, 0]])
s3 = np.array([[1, 0], [0, -1]], complex)
I2 = np.eye(2)


def kron(*ms):
    out = np.eye(1)
    for m in ms:
        out = np.kron(out, m)
    return out


def gammas(rep=1):
    g = []
    for k in range(5):
        for s in (s1, s2):
            g.append(kron(*([s3] * k + [s] + [I2] * (4 - k))))
    p = np.eye(32)
    for m in g:
        p = p @ m
    g.append(1j * p * rep)
    return g


def products(g):
    G3 = {k: g[k[0]] @ g[k[1]] @ g[k[2]] for k in itertools.combinations(range(11), 3)}
    G5 = {k: g[k[0]] @ g[k[1]] @ g[k[2]] @ g[k[3]] @ g[k[4]] for k in itertools.combinations(range(11), 5)}
    G2 = {k: g[k[0]] @ g[k[1]] for k in itertools.combinations(range(11), 2)}
    return G2, G3, G5


def sign_sorted(seq):
    s = 1
    seq = list(seq)
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                s = -s
    return s


def omega(Gf, G3, G5, k):
    """Omega_a for a 4-form Gf (full antisymmetric 11^4 array)"""
    out = []
    quads = list(itertools.combinations(range(11), 4))
    for a in range(11):
        m = np.zeros((32, 32), complex)
        for q in quads:
            if a in q:
                continue
            v = Gf[q]
            if v == 0:
                continue
            key = tuple(sorted((a,) + q))
            m += 24 * v * sign_sorted((a,) + q) * G5[key]
        for t in itertools.combinations(range(11), 3):
            if a in t:
                continue
            v = Gf[(a,) + t]
            if v == 0:
                continue
            m -= 8 * 6 * v * G3[t]
        out.append(k * m)
    return out


def integrability(Rf, Gf, nabf, kappa, sR=1, rep=1):
    g = gammas(rep)
    G2, G3, G5 = products(g)
    k = kappa / 288
    Om = omega(Gf, G3, G5, k)
    dOm = [omega(nabf[a], G3, G5, k) for a in range(11)]      # dOm[a][b] = Omega_b built from nabla_a G
    rows = []
    for a, b in itertools.combinations(range(11), 2):
        m = np.zeros((32, 32), complex)
        for (c, d), Gcd in G2.items():
            m += sR * 0.5 * Rf[c, d, a, b] * Gcd
        m += dOm[a][b] - dOm[b][a] + Om[a] @ Om[b] - Om[b] @ Om[a]
        rows.append(m)
    S = np.linalg.svd(np.vstack(rows), compute_uv=False)
    return np.sort(S)
