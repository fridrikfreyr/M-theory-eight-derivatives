"""chiral_jets.py -- on-shell jets at a point of the chiral sector C_s of AdS4 (L = 1), exactly mod p.

C_s: W = W^(s), F = F^(s) (X^(s) = (X - s i *X)/2, *X_ab = (1/2) eps_ab^cd X_cd, eps_0123 = +1), so Sigma_ab = 0,
the Riemann tensor is R = R0 + W with R0_abcd = -(g_ac g_bd - g_ad g_bc), and nabla R = nabla W.
Jets (lower indices, outermost derivative first; Lorentzian eta = diag(-1,1,1,1); i = sqrt(-1) mod p):
    F, T = nabla F, U = nabla nabla F, J3 = nabla^3 F;   W, V = nabla W, Z = nabla nabla W.
Each is the solution of its linear conditions: commutators of adjacent derivatives,
    [nabla_x, nabla_y] X_{c..} = - sum_slots R^e_{c x y} X_{..e..}
(our curvature convention, as fourfield.comm_R0 and weight4.comm), Bianchi and Maxwell in the last derivative (second
Bianchi for W, no source on C_s), chirality s on the form pair; plus a random free part (kernel of the homogeneous
conditions). Free dimensions on C_s (asserted): T 8, U 15, J3 24 (= (k+3)(k+1)), V 12, Z 21.
W and its free jets scale with mu, F and its free jets with eps (scale()).
"""
import itertools
import random
import numpy as np
from fractions import Fraction
import fourfield as ff
from geometry import weyl_basis_4d, maxwell_jet_basis, eps4

ETAI = ff.ETAI
G = np.diag(ETAI).astype(np.int64)


def modq(x, p):
    x = Fraction(x)
    return x.numerator % p * pow(x.denominator % p, p - 2, p) % p


def sqrt_m1(p):
    for x in range(2, p):
        if pow(x, (p - 1) // 2, p) == p - 1:
            return pow(x, (p - 1) // 4, p)


class ChiralJets:
    def __init__(self, p, s, seed=1):
        self.p, self.s = p, s
        self.i = sqrt_m1(p)
        self.rng = random.Random(seed)
        self.half = pow(2, p - 2, p)
        e = np.vectorize(lambda x: modq(x, p), otypes=[object])(eps4()).astype(np.int64)
        # eps with the last two indices raised: E[a,b,c,d] = eps_ab^cd
        self.E = e * np.array(ETAI)[None, None, :, None] * np.array(ETAI)[None, None, None, :] % p
        self.R0 = np.zeros((4,) * 4, dtype=np.int64)
        for a, b, c, d in itertools.product(range(4), repeat=4):
            self.R0[a, b, c, d] = -(G[a, c] * G[b, d] - G[a, d] * G[b, c]) % p
        WB = [np.vectorize(lambda x: modq(x, p), otypes=[object])(w).astype(np.int64) for w in weyl_basis_4d()]
        self.WB = WB
        self.Wch = self._span([self.proj(w, 0) for w in WB])
        F2 = []
        for a, b in ff.PAIRS:
            f = np.zeros((4, 4), dtype=np.int64)
            f[a, b], f[b, a] = 1, p - 1
            F2.append(f)
        self.Fch = self._span([self.proj(f, 0) for f in F2])
        TB = [np.vectorize(lambda x: modq(x, p), otypes=[object])(t).astype(np.int64) for t in maxwell_jet_basis()]
        self.Tch = self._span([self.proj(t, 1) for t in TB])
        assert (len(self.Wch), len(self.Fch), len(self.Tch)) == (5, 3, 8)
        self._build()

    # ---------------------------------------------------------------- helpers
    def dual(self, X, ax):
        """Hodge dual on axes (ax, ax+1)."""
        p = self.p
        n = X.ndim
        L = 'ABCDEFGHIJKL'[:n]
        src = L[:ax] + 'yz' + L[ax + 2:]
        out = np.einsum('%s%syz,%s->%s' % (L[ax], L[ax + 1], src, L), self.E, X) % p
        return out * self.half % p

    def proj(self, X, ax):
        p = self.p
        return (X - self.s * self.i * self.dual(X, ax)) % p * self.half % p

    def _span(self, ts):
        p = self.p
        M = np.array([t.reshape(-1) for t in ts], dtype=np.int64) % p
        R, piv = ff.rref(M, p)
        return [r.reshape(ts[0].shape) for r in R]

    def comm(self, X, R, lead=0):
        """-sum over the non-lead slots of X: R^e_{c x y} X_{..e..}; output axes lead + (x, y) + rest of X."""
        p = self.p
        Ru = np.einsum('ef,fcxy->ecxy', G, R) % p
        nt = X.ndim - lead
        Ls = 'ijklmn'[:lead]
        tr = 'CDEFGHIJ'[:nt]
        out = np.zeros(X.shape[:lead] + (4, 4) + X.shape[lead:], dtype=np.int64)
        for k in range(nt):
            src = tr[:k] + 'z' + tr[k + 1:]
            out = (out - np.einsum('z%sAB,%s%s->%sAB%s' % (tr[k], Ls, src, Ls, tr), Ru, X)) % p
        return out

    # ---------------------------------------------------------------- linear systems for the jets
    def _system(self, shape, param, conds):
        """param: (nvars, *shape) basis tensors; conds: list of (name, linear map acting on arrays with a leading
        batch axis). Returns the stacked constraint matrix and the row slices of each condition."""
        p = self.p
        rows, sl, r0 = [], {}, 0
        for name, f in conds:
            M = f(param) % p
            M = M.reshape(M.shape[0], -1).T          # (ncond_components, nvars)
            rows.append(M)
            sl[name] = (r0, r0 + M.shape[0])
            r0 += M.shape[0]
        A = np.vstack(rows) % p
        return A, sl

    def _prep(self, name, shape, param, conds, nfree):
        p = self.p
        A, sl = self._system(shape, param, conds)
        R, piv = ff.rref(A, p)
        N = ff.nullspace_p(A, p)
        assert len(N) == nfree, (name, len(N), nfree)
        setattr(self, name, dict(A=A, sl=sl, param=param, N=N, conds=conds))

    def _solve(self, name, rhs, free):
        """Particular solution of A x = rhs (rhs: dict cond name -> tensor) plus N^T free; returns the tensor."""
        p = self.p
        S = getattr(self, name)
        A, sl, param, N = S['A'], S['sl'], S['param'], S['N']
        b = np.zeros(A.shape[0], dtype=np.int64)
        for k, t in rhs.items():
            a0, a1 = sl[k]
            b[a0:a1] = t.reshape(-1) % p
        x = ff.solve_p(A, b.reshape(-1, 1), p)[:, 0]
        x = (x + N.T @ free) % p
        return np.einsum('v,v...->...', x, param) % p

    def _build(self):
        p = self.p
        # F-jets: parametrize the last pair antisymmetric
        def fparam(k):
            out = []
            for xs in itertools.product(range(4), repeat=k):
                for a, b in ff.PAIRS:
                    t = np.zeros((4,) * (k + 2), dtype=np.int64)
                    t[xs + (a, b)] = 1
                    t[xs + (b, a)] = p - 1
                    out.append(t)
            return np.array(out)

        def bianchi_last(X):          # sum over cyclic (x, a, b) of the last three axes (x = last derivative)
            return X + np.einsum('...abx->...xab', X) + np.einsum('...bxa->...xab', X)

        def maxwell_last(X):
            return np.einsum('...xxb->...b', X * np.array(ETAI)[:, None])

        def chir(ax):
            return lambda X: (X + self.s * self.i * self.dual(X, ax)) % p      # eigen-equation *X = s i X

        def antis(pos):
            return lambda X: X - np.swapaxes(X, pos, pos + 1)

        # U = nabla nabla F (batch axis 0 in every condition)
        self._prep('U', (4,) * 4, fparam(2),
                   [('c0', antis(1)), ('bian', bianchi_last), ('max', maxwell_last), ('chi', chir(3))], 15)
        self._prep('J3', (4,) * 5, fparam(3),
                   [('c0', antis(1)), ('c1', antis(2)), ('bian', bianchi_last), ('max', maxwell_last),
                    ('chi', chir(4))], 24)
        # W-jets: Weyl symmetric in the last four axes
        def wparam(k):
            out = []
            for xs in itertools.product(range(4), repeat=k):
                for w in self.WB:
                    t = np.zeros((4,) * (k + 4), dtype=np.int64)
                    t[xs] = w
                    out.append(t)
            return np.array(out)

        def bian2(X):                  # sum_cyc over (last derivative x, a, b) of X[..., x, a, b, c, d]
            return X + np.einsum('...abxcd->...xabcd', X) + np.einsum('...bxacd->...xabcd', X)

        self._prep('V', (4,) * 5, wparam(1), [('bian', bian2), ('chi', chir(2))], 12)
        self._prep('Z', (4,) * 6, wparam(2), [('c0', antis(1)), ('bian', bian2), ('chi', chir(3))], 21)

    # ---------------------------------------------------------------- a sample
    def rand_in(self, basis, scale=1):
        r = self.rng
        return sum(r.randint(-50, 50) * b for b in basis) * scale % self.p

    def low(self):
        """Random low data (W, F, T) of C_s at unit scale."""
        return self.rand_in(self.Wch), self.rand_in(self.Fch), self.rand_in(self.Tch)

    def free(self):
        r = self.rng
        return {k: np.array([r.randint(-50, 50) for _ in range(len(getattr(self, k)['N']))], dtype=np.int64)
                for k in ('U', 'J3', 'V', 'Z')}

    def jets(self, W, F, T, fr, mu=1, eps=1):
        """All jets at scale (mu, eps): W, F, T scaled, free parts of U, J3 scaled by eps, of V, Z by mu."""
        p = self.p
        W, F, T = W * mu % p, F * eps % p, T * eps % p
        R = (self.R0 + W) % p
        V = self._solve('V', {}, fr['V'] * mu % p)
        Z = self._solve('Z', {'c0': self.comm(W, R)}, fr['Z'] * mu % p)
        U = self._solve('U', {'c0': self.comm(F, R)}, fr['U'] * eps % p)
        # J3[x,y,z,a,b]: (x,y) commutator on T; (y,z): nabla_x of the commutator on F
        c0 = self.comm(T, R)
        Ru = np.einsum('ef,xfcyz->xecyz', G, V) % p          # (nabla_x R)^e_{c y z}
        t1 = np.zeros((4,) * 5, dtype=np.int64)
        for k in range(2):
            src = 'ab'[:k] + 'z' + 'ab'[k + 1:]
            t1 = (t1 - np.einsum('xz%sYZ,%s->xYZab' % ('ab'[k], src), Ru, F)) % p
        t2 = self.comm(T, R, lead=1)                         # acts on (a, b) of T_x..: axes x, y, z, a, b
        J3 = self._solve('J3', {'c0': c0, 'c1': (t1 + t2) % p}, fr['J3'] * eps % p)
        return {'W': W, 'V': V, 'Z': Z, 'F': F, 'T': T, 'U': U, 'J3': J3}
