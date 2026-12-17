"""target.py -- the on-shell density P predicted by eq:4daction (BCHR invariants + the D-term), in the units of
L_red (Lorentzian, code conventions of geometry.py: delta I = -K int sqrt(g) L_red in the Euclidean continuation), on
the round quotient (a0, a2) = (31104, 3456), L = 1:

    P = a0 + a2 W.W + (a0/24 - a2) F.F - (a2/2) Sigma.Sigma + L_D,

derived from eq:W2-4dcomponents with c1 = -K a2, v = -K a0 (eq:W2-4dcoeffs): on shell L_GB = W^2 + 24 - Sigma^2/2,
L_W2 = W^2 - F^2 - Sigma^2/2, delta n (6 + F^2/4); S_4 contains -K S_D, so L_D enters with + in units of -K
(s_D = +1, fixed by t8t8 W^4 = 96 |W+.W+|^2).  L_D is eq:W2-LD, every line, with
    X^(s) = (X - s i *X)/2,  *X_ab = (1/2) eps_ab^cd X_cd,  eps_0123 = +1   (s = +1 labelled '+'; L_D is symmetric
    under + <-> -, so the labelling does not matter),
    (W+F+)_ab = W+_abcd F+^cd,  F+W+F+ = F+^ab (W+F+)_ab,  |X+|^2 = X+ X-,  A = F+.F+,  Abar = F-.F-,
and the on-shell reductions (checked against the generic jets of jets.py, with controls):
    Box F_ab = -4 F_ab - W_abcd F^cd,       nabla^a W_abcd = (nabla_c Sigma_bd - nabla_d Sigma_bc)/4,
    nabla^a (W+)_abcd = the same, dualized (+) on the pair cd (left and right duals of a Weyl tensor agree).
Everything is exact mod p (p = 1 mod 4, i = sqrt(-1) mod p).  terms() returns the separate lines for diagnostics.
"""
import numpy as np
import common as cm
from chiral_jets import sqrt_m1

ETA = np.array([-1, 1, 1, 1], dtype=np.int64)
A0, A2 = 31104, 3456
LD_COEF = dict(T1=96, T2=768, T3=24, T4=1536, T5=-816, T6=24, T7=384, T8=192, T9=-192, T10=-96, T11=-384)


class Target:
    def __init__(self, p, a0=A0, a2=A2, coef=None, sD=1):
        self.p = p
        self.i = sqrt_m1(p)
        self.i2 = pow(2, p - 2, p)
        self.i4 = pow(4, p - 2, p)
        self.a0, self.a2, self.sD = a0, a2, sD
        self.coef = dict(LD_COEF, **(coef or {}))
        e = cm.eps_lower(p)
        self.E = e * ETA[None, None, :, None] * ETA[None, None, None, :] % p     # eps_ab^cd

    def up(self, X, *axes):
        for ax in axes:
            sh = [1] * X.ndim
            sh[ax] = 4
            X = X * ETA.reshape(sh) % self.p
        return X

    def dual(self, X, ax):
        p, n = self.p, X.ndim
        L = 'ABCDEFGHIJKL'[:n]
        src = L[:ax] + 'yz' + L[ax + 2:]
        return np.einsum('%s%syz,%s->%s' % (L[ax], L[ax + 1], src, L), self.E, X) % p * self.i2 % p

    def proj(self, X, ax, s):
        return (X - s * self.i * self.dual(X, ax)) % self.p * self.i2 % self.p

    def c3(self, spec, *ops):
        """einsum of several int64 residue arrays, reduced mod p after every pairwise product (a single
        three-factor einsum sums products of size p^3 and overflows int64)."""
        p = self.p
        ins, out = spec.split('->')
        subs = ins.split(',')
        cur, cs = ops[0] % p, subs[0]
        for i in range(1, len(ops)):
            later = set(''.join(subs[i + 1:]) + out)
            both = cs + subs[i]
            o = out if i == len(ops) - 1 else ''.join(sorted(set(l for l in both if l in later), key=both.index))
            cur = np.einsum('%s,%s->%s' % (cs, subs[i], o), cur, ops[i] % p) % p
            cs = o
        return cur

    def dot(self, X, Y):
        """full contraction X_{abc..} Y^{abc..}"""
        return int(np.sum(X * self.up(Y, *range(Y.ndim))) % self.p)

    def sigma(self, F):
        p = self.p
        S = np.einsum('ac,bc->ab', F, self.up(F, 1)) % p
        return (S - np.diag(ETA) * self.dot(F, F) % p * self.i4) % p

    def dsigma(self, F, T):
        p = self.p
        t = (np.einsum('xac,bc->xab', T, self.up(F, 1)) + np.einsum('ac,xbc->xab', F, self.up(T, 2))) % p
        tr = np.einsum('cd,xcd->x', self.up(F, 0, 1), T) % p
        return (t - np.einsum('ab,x->xab', np.diag(ETA), tr) % p * self.i2) % p

    def terms(self, W, F, T):
        p = self.p
        S = self.sigma(F)
        dS = self.dsigma(F, T)
        boxF = (-4 * F - np.einsum('abcd,cd->ab', W, self.up(F, 0, 1))) % p
        divW = (np.einsum('cbd->bcd', dS) - np.einsum('dbc->bcd', dS)) % p * self.i4 % p      # nabla^a W_a bcd
        out = {}
        Wp, Wm = self.proj(W, 0, 1), self.proj(W, 0, -1)
        Fp, Fm = self.proj(F, 0, 1), self.proj(F, 0, -1)
        Tp, Tm = self.proj(T, 1, 1), self.proj(T, 1, -1)
        bp, bm = self.proj(boxF, 0, 1), self.proj(boxF, 0, -1)
        dWp, dWm = self.proj(divW, 1, 1), self.proj(divW, 1, -1)        # dual on the pair (c, d)
        A, Ab = self.dot(Fp, Fp), self.dot(Fm, Fm)
        WWp, WWm = self.dot(Wp, Wp), self.dot(Wm, Wm)
        WFp = np.einsum('abcd,cd->ab', Wp, self.up(Fp, 0, 1)) % p
        WFm = np.einsum('abcd,cd->ab', Wm, self.up(Fm, 0, 1)) % p
        # nabla^mu (W+ F+)_{mu nu} = (nabla^mu W+_{mu nu rho sigma}) F+^{rho sigma} + W+_{mu nu rho sigma} nabla^mu F+^{rho sigma}
        def divWF(dW, Wx, Tx, Fx):
            return (np.einsum('brs,rs->b', dW, self.up(Fx, 0, 1))
                    + np.einsum('mbrs,mrs->b', Wx, self.up(Tx, 0, 1, 2))) % p
        DWFp, DWFm = divWF(dWp, Wp, Tp, Fp), divWF(dWm, Wm, Tm, Fm)
        dA = 2 * np.einsum('ab,xab->x', self.up(Fp, 0, 1), Tp) % p       # partial_x A
        dAb = 2 * np.einsum('ab,xab->x', self.up(Fm, 0, 1), Tm) % p
        boxA = (2 * self.dot(Tp, Tp) + 2 * self.dot(Fp, bp)) % p
        boxAb = (2 * self.dot(Tm, Tm) + 2 * self.dot(Fm, bm)) % p
        FWFp, FWFm = self.dot(Fp, WFp), self.dot(Fm, WFm)
        c = self.coef
        out['T1'] = c['T1'] * (WWp - 6 * A) * (WWm - 6 * Ab) % p
        out['T2'] = c['T2'] * int(np.sum(DWFp * self.up(DWFm, 0)) % p) % p
        out['T3'] = c['T3'] * boxA * boxAb % p
        out['T4'] = c['T4'] * A * Ab % p
        out['T5'] = c['T5'] * int(np.sum(dA * self.up(dAb, 0)) % p) % p
        out['T6'] = c['T6'] * int(self.c3('mn,m,n->', self.up(S, 0, 1), dA, dAb)) % p
        out['T7'] = c['T7'] * (Ab * FWFp + A * FWFm) % p
        out['T8'] = c['T8'] * FWFm * FWFp % p
        # -192 (W-F-)^{mu rho} (W+F+)_{nu rho} Sigma_mu^nu
        out['T9'] = c['T9'] * int(self.c3('mr,nr,mn->', self.up(WFm, 0, 1), WFp, self.up(S, 1))) % p
        # -96 [ nabla^mu F+_{nu rho} (W+F+)^{nu rho} partial_mu Abar + c.c. ]
        x1 = self.c3('mnr,nr,m->', self.up(Tp, 0), self.up(WFp, 0, 1), dAb)
        x2 = self.c3('mnr,nr,m->', self.up(Tm, 0), self.up(WFm, 0, 1), dA)
        out['T10'] = c['T10'] * int(x1 + x2) % p
        # -384 [ F+^{mu nu} partial_mu Abar nabla^rho (W+F+)_{rho nu} + c.c. ]
        y1 = self.c3('mn,m,n->', self.up(Fp, 0, 1), dAb, DWFp)
        y2 = self.c3('mn,m,n->', self.up(Fm, 0, 1), dA, DWFm)
        out['T11'] = c['T11'] * int(y1 + y2) % p
        LD = sum(out.values()) % p
        a0, a2 = self.a0, self.a2
        out['BCHR'] = (a0 + a2 * self.dot(W, W) + (cm.modq(cm.Fraction(a0, 24), p) - a2) * self.dot(F, F)
                       - a2 * self.dot(S, S) * self.i2) % p
        out['LD'] = LD
        out['P'] = (out['BCHR'] + self.sD * LD) % p
        return out

    def __call__(self, W, F, T):
        return self.terms(W, F, T)['P']
