"""Spinor-trace quartics of the supercovariant curvature C_ab = [D_a, D_b] (parallel flux), exact mod p.

Euclidean signature (complexified points; every identity used is polynomial).
C_ab = (1/4) R_abcd Gamma^cd + [Xi_a, Xi_b],  Xi_a = (1/288)(Gamma_a G_(4) - 12 G_a(3)),
with G_(4) = G_bcde Gamma^bcde and G_a(3) = G_acde Gamma^cde (sums over all index orders).
"""
import itertools, numpy as np, modp
from modp import D

QUADS = list(itertools.combinations(range(D), 4))
TRIPS = list(itertools.combinations(range(D), 3))


def gammas():
    P, i = modp.P, modp.I
    s1 = np.array([[0, 1], [1, 0]], np.int64); s2 = np.array([[0, P - i], [i, 0]], np.int64)
    s3 = np.array([[1, 0], [0, P - 1]], np.int64); e2 = np.eye(2, dtype=np.int64)
    def kron(ms):
        out = np.eye(1, dtype=np.int64)
        for m in ms: out = np.kron(out, m) % P
        return out
    e = []
    for k in range(5):
        e.append(kron([s3]*k + [s1] + [e2]*(4 - k))); e.append(kron([s3]*k + [s2] + [e2]*(4 - k)))
    e.append(kron([s3]*5))
    for a in range(D):
        for b in range(D):
            assert (((e[a] @ e[b] + e[b] @ e[a]) - 2*(a == b)*np.eye(32, dtype=np.int64)) % P == 0).all()
    return e


def mm(*ms):
    out = ms[0]
    for m in ms[1:]: out = out @ m % modp.P
    return out


class Cliff:
    def __init__(self):
        self.g = gammas()
        self.g2 = {(c, d): mm(self.g[c], self.g[d]) for c, d in itertools.combinations(range(D), 2)}
        self.g3 = {t: mm(*[self.g[x] for x in t]) for t in TRIPS}
        self.g4 = {q: mm(*[self.g[x] for x in q]) for q in QUADS}

    def K(self, G):
        """[Xi_a, Xi_b] for the dense four-form G."""
        P = modp.P
        G4 = sum(24*int(G[q]) % P*self.g4[q] for q in QUADS if G[q]) % P
        Xi = []
        inv = pow(288, P - 2, P)
        for a in range(D):
            G3 = np.zeros((32, 32), np.int64)
            for t in TRIPS:
                if a not in t and G[(a,) + t]:
                    G3 = (G3 + 6*int(G[(a,) + t]) % P*self.g3[t]) % P
            Xi.append(inv*((self.g[a] @ G4 - 12*G3) % P) % P)
        K = np.zeros((D, D, 32, 32), np.int64)
        for a in range(D):
            for b in range(D):
                K[a, b] = (Xi[a] @ Xi[b] - Xi[b] @ Xi[a]) % P
        return K

    def Rhat(self, R):
        P = modp.P
        out = np.zeros((D, D, 32, 32), np.int64)
        for a in range(D):
            for b in range(D):
                out[a, b] = sum(int(R[a, b, c, d])*self.g2[c, d] % P for (c, d) in self.g2 if R[a, b, c, d]) % P \
                    if R[a, b].any() else 0
        return out*pow(2, P - 2, P) % P  # (1/4) sum over all c,d = (1/2) sum over c<d

    def project2(self, C):
        """Gamma^(2) part of each C_ab: sum_{c<d} k_cd Gamma_c Gamma_d, k_cd = -tr(Gamma_c Gamma_d C)/32."""
        P = modp.P
        inv = pow(32, P - 2, P)
        out = np.zeros_like(C); coeff = np.zeros((D,)*4, np.int64)
        for a in range(D):
            for b in range(D):
                for (c, d), g in self.g2.items():
                    k = (-int(np.einsum('ij,ji->', g, C[a, b]) % P)*inv) % P
                    if k:
                        coeff[a, b, c, d] = k; coeff[a, b, d, c] = (P - k) % P
                        out[a, b] = (out[a, b] + k*g) % P
        return out, coeff

    def one_form_part(self, C):
        """Coefficient of Gamma_d in sum_b Gamma_b C_ab."""
        P = modp.P
        inv = pow(32, P - 2, P)
        X = [sum(self.g[b] @ C[a, b] % P for b in range(D)) % P for a in range(D)]
        return np.array([[int(np.einsum('ij,ji->', self.g[d], X[a]) % P)*inv % P for d in range(D)] for a in range(D)])


# t8 on the form indices: t8(F1..F4) = 8[tr(1234)+tr(1324)+tr(1342)] - 2[tr(12)tr(34)+tr(13)tr(24)+tr(14)tr(23)]
T8 = [(8, ('ab', 'bc', 'cd', 'da')), (8, ('ab', 'cd', 'bc', 'da')), (8, ('ab', 'da', 'bc', 'cd')),
      (-2, ('ab', 'ba', 'cd', 'dc')), (-2, ('ab', 'cd', 'ba', 'dc')), (-2, ('ab', 'cd', 'dc', 'ba'))]
SPIN = {'str': ('ij', 'jk', 'kl', 'li'), 'tt': ('ij', 'ji', 'kl', 'lk')}


def t8_trace(Cs, kind):
    """t8^{a1..a8} Tr(C1_{a1a2} C2_{a3a4} C3_{a5a6} C4_{a7a8}) ('str'), or with Tr(C1C2)Tr(C3C4) ('tt')."""
    tot = 0
    for c, forms in T8:
        spec = [f + s for f, s in zip(forms, SPIN[kind])]
        tot += c*modp.contract(spec, list(Cs))
    return tot % modp.P


def euler_trace(Cs, cl):
    """sum over distinct a1..a8 of Tr(Gamma_a1...Gamma_a8 C1_{a1a2} C2_{a3a4} C3_{a5a6} C4_{a7a8})."""
    P = modp.P
    V = {(x, y): 2*Cs[0][x, y] % P for x, y in itertools.combinations(range(D), 2)}
    for level in (1, 2, 3):
        W = {}
        for J in itertools.combinations(range(D), 2*level + 2):
            acc = np.zeros((32, 32), np.int64)
            for x, y in itertools.combinations(J, 2):
                rest = tuple(z for z in J if z not in (x, y))
                sgn = modp.perm_sign(rest + (x, y))
                acc = (acc + sgn*(V[rest] @ (2*Cs[level][x, y] % P) % P)) % P
            W[J] = acc
        V = W
    return sum(int(np.einsum('ij,ji->', mm(*[cl.g[x] for x in I]), V[I]) % P) for I in V) % P


def interp_coeff(vals, power):
    """Coefficient of lambda^power of the quartic through (lambda, vals) for lambda = 0..4."""
    P = modp.P
    A = np.array([[pow(l, k, P) for k in range(5)] for l in range(5)], np.int64)
    return modp.solve(A, vals)[power]


def lorentz_projection(c1=1, c2=1, seed=1):
    """Exact Lorentzian Gamma^(2) projection of [Xi_a, Xi_b] with Xi_a = (c1 Gamma_a G_(4) - 12 c2 G_a(3))/288.

    Integer flux and gammas with entries in {0, +-1, +-i}, so the complex128 products are exact Gaussian
    integers (asserted below 2^52). Returns (sign, fit, residual_zero): sign = +1 if the Gamma^(1) part of
    Gamma^b [Xi_a, Xi_b] is +(M/12 - g S/144)/2, -1 for the opposite sign, 0 otherwise; fit = the
    coefficients of (H_ab,cd, H_ac,bd - H_ad,bc, g^M, S I) as sympy Rationals.
    """
    import random, sympy as sp
    rng = random.Random(seed)
    s1 = np.array([[0, 1], [1, 0]], complex); s2 = np.array([[0, -1j], [1j, 0]]); s3 = np.array([[1, 0], [0, -1]], complex)
    def kron(ms):
        out = np.eye(1)
        for m in ms: out = np.kron(out, m)
        return out
    e = []
    for k in range(5):
        e.append(kron([s3]*k + [s1] + [np.eye(2)]*(4 - k))); e.append(kron([s3]*k + [s2] + [np.eye(2)]*(4 - k)))
    e.append(kron([s3]*5))
    eta = [-1] + [1]*10
    Gl = [1j*e[10]] + e[:10]
    Gu = [eta[a]*Gl[a] for a in range(D)]
    def prod(idx):
        m = np.eye(32, dtype=complex)
        for i in idx: m = m @ Gu[i]
        return m
    Gc = {q: rng.choice([-2, -1, 1, 2]) for q in QUADS}
    def Gv(i):
        if len(set(i)) < 4: return 0
        return modp.perm_sign(i)*Gc[tuple(sorted(i))]
    G4 = sum(24*v*prod(q) for q, v in Gc.items())
    G3 = [sum(6*Gv((a,) + t)*prod(t) for t in TRIPS if a not in t) for a in range(D)]
    Xi = [c1*(Gl[a] @ G4) - 12*c2*G3[a] for a in range(D)]           # 288 Xi_a
    def tr(m):
        t = np.trace(m)
        assert abs(t.imag) < 1e-6 and abs(t.real - round(t.real)) < 1e-6 and abs(t.real) < 2**52
        return int(round(t.real))
    F = sp.Rational(1, 288**2)
    Com = [[Xi[a] @ Xi[b] - Xi[b] @ Xi[a] for b in range(D)] for a in range(D)]
    Hc = {}
    def H(a, b, c, d):
        if (a, b, c, d) not in Hc:
            Hc[a, b, c, d] = sum(eta[i]*eta[j]*Gv((a, b, i, j))*Gv((c, d, i, j)) for i in range(D) for j in range(D))
        return Hc[a, b, c, d]
    M = [[sum(eta[i]*H(a, i, b, i) for i in range(D)) for b in range(D)] for a in range(D)]
    S = sum(eta[a]*M[a][a] for a in range(D))
    g = lambda x, y: eta[x]*(x == y)
    one = {(a, d): F*sum(tr(Gl[d] @ Gu[b] @ Com[a][b]) for b in range(D))/32 for a in range(D) for d in range(D)}
    want = {(a, d): sp.Rational(1, 2)*(sp.Rational(M[a][d], 12) - g(a, d)*sp.Rational(S, 144)) for a in range(D) for d in range(D)}
    sign = 1 if all(one[k] == want[k] for k in one) else -1 if all(one[k] == -want[k] for k in one) else 0
    rows, rhs = [], []
    for a, b in itertools.combinations(range(D), 2):
        for c, d in itertools.combinations(range(D), 2):
            rows.append([H(a, b, c, d), H(a, c, b, d) - H(a, d, b, c),
                         g(a, c)*M[b][d] - g(a, d)*M[b][c] - g(b, c)*M[a][d] + g(b, d)*M[a][c],
                         S*(g(a, c)*g(b, d) - g(a, d)*g(b, c))])
            rhs.append(-F*tr(Gl[c] @ Gl[d] @ Com[a][b])/16)
    A, y = sp.Matrix(rows), sp.Matrix(rhs)
    fit = (A.T*A).LUsolve(A.T*y)
    return sign, list(fit), (A*fit - y).is_zero_matrix and A.rank() == 4
