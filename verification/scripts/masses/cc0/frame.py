"""frame.py -- Cartan structure equations in an orthonormal Euclidean frame (sympy, exact).

A frame is given by
  * D, the dimension;
  * deriv[a](f): the frame vector E_a acting on a scalar sympy expression f (functions of the base coordinates);
  * C[a][(b, c)] for b < c: the structure functions in  de^a = sum_{b<c} C^a_{bc} e^b ^ e^c.
Conventions: de^a = -omega^a_b ^ e^b, omega_ab = omega_abc e^c, omega_abc = -omega_bac (Euclidean, indices down);
  omega_abc = (C_abc + C_bca - C_cab)/2 with C_abc = C^a_{bc} antisymmetric in bc;
  R_abde = E_d omega_abe - E_e omega_abd + omega_abc C^c_de + omega_acd omega_cbe - omega_ace omega_cbd,
  so that a round sphere has R_abab = +1/radius^2 (checked in check_so4.py);
  nabla_c T_{b1..bk} = E_c T_{b1..bk} - sum_j omega_{a b_j c} T_{..a..}.
"""
import itertools

import sympy as sp


class Frame:
    def __init__(self, D, deriv, Cdict):
        self.D = D
        self.deriv = deriv
        C = {}
        for a, dd in Cdict.items():
            for (b, c), v in dd.items():
                if v != 0:
                    C[(a, b, c)] = v
                    C[(a, c, b)] = -v
        self.C = C
        self._omega()

    def Cf(self, a, b, c):
        return self.C.get((a, b, c), 0)

    def _omega(self):
        D = self.D
        om = {}
        for a, b, c in itertools.product(range(D), repeat=3):
            v = (self.Cf(a, b, c) + self.Cf(b, c, a) - self.Cf(c, a, b)) / 2
            if v != 0:
                om[(a, b, c)] = sp.sympify(v)
        self.om = om

    def w(self, a, b, c):
        return self.om.get((a, b, c), 0)

    def riemann(self, simplify=None):
        """dict {(a,b,d,e): expr} over all index values with nonzero value (simplify: optional callable)."""
        D = self.D
        R = {}
        Ckeys = {}
        for (c, d, e), v in self.C.items():
            Ckeys.setdefault((d, e), []).append((c, v))
        wa = {}
        for (a, b, c), v in self.om.items():
            wa.setdefault(a, []).append((b, c, v))     # omega_{a b c}
        for a, b in itertools.product(range(D), repeat=2):
            if a >= b:
                continue
            for d, e in itertools.product(range(D), repeat=2):
                if d >= e:
                    continue
                val = 0
                wabe, wabd = self.w(a, b, e), self.w(a, b, d)
                if wabe != 0:
                    val += self.deriv[d](wabe)
                if wabd != 0:
                    val -= self.deriv[e](wabd)
                for c, v in Ckeys.get((d, e), []):
                    val += self.w(a, b, c) * v
                for c in range(D):
                    val += self.w(a, c, d) * self.w(c, b, e) - self.w(a, c, e) * self.w(c, b, d)
                if val != 0:
                    if simplify:
                        val = simplify(val)
                    if val != 0:
                        R[(a, b, d, e)] = val
        full = {}
        for (a, b, d, e), v in R.items():
            for (x, y, s1) in ((a, b, 1), (b, a, -1)):
                for (z, t, s2) in ((d, e, 1), (e, d, -1)):
                    full[(x, y, z, t)] = s1 * s2 * v
        return full

    def nabla(self, T, rank, simplify=None):
        """T: dict {index tuple: expr} (all components). Returns dict {(c,)+idx: expr} of nabla_c T_idx."""
        D = self.D
        out = {}
        keys = set(T)
        # candidate output indices: all (c, idx) where idx can be reached
        cand = set()
        for idx in keys:
            for c in range(D):
                cand.add((c,) + idx)
                for j in range(rank):
                    for b in range(D):
                        if (idx[j], b, c) in self.om or (b, idx[j], c) in self.om:
                            new = idx[:j] + (b,) + idx[j + 1:]
                            cand.add((c,) + new)
        for key in cand:
            c, idx = key[0], key[1:]
            val = 0
            if idx in T:
                val += self.deriv[c](T[idx])
            for j in range(rank):
                for a in range(D):
                    oa = self.w(a, idx[j], c)
                    if oa != 0:
                        t = idx[:j] + (a,) + idx[j + 1:]
                        if t in T:
                            val -= oa * T[t]
            if val != 0:
                if simplify:
                    val = simplify(val)
                if val != 0:
                    out[key] = val
        return out


def perm_sign(seq):
    s = 1
    seq = list(seq)
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                s = -s
            elif seq[i] == seq[j]:
                return 0
    return s


def form_components(comps, rank):
    """comps: {sorted index tuple: value} of a p-form -> all antisymmetric components."""
    out = {}
    for idx, v in comps.items():
        for perm in itertools.permutations(range(rank)):
            t = tuple(idx[p] for p in perm)
            out[t] = perm_sign(perm) * v
    return out
