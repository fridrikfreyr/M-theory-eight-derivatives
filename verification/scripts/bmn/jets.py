"""jets.py -- second-order Taylor jets in (dr, dz) with Dual (or mpf) coefficients.

A jet is c0 + c1 dr + c2 dz + c3 dr^2 + c4 dr dz + c5 dz^2, truncated at total degree 2.
Partials: f = c0, f_r = c1, f_z = c2, f_rr = 2 c3, f_rz = c4, f_zz = 2 c5.
"""
import mpmath as mp
from dual import Dual, dexp, dlog

# product table: (i, j) -> k for monomials of degree <= 2
_DEG = [0, 1, 1, 2, 2, 2]
_EXP = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
_IDX = {e: k for k, e in enumerate(_EXP)}
_TABLE = []
for i, (a1, b1) in enumerate(_EXP):
    for j, (a2, b2) in enumerate(_EXP):
        e = (a1 + a2, b1 + b2)
        if sum(e) <= 2:
            _TABLE.append((i, j, _IDX[e]))


def _zero(x):
    return isinstance(x, (int,)) and x == 0


class Jet:
    __slots__ = ('c',)

    def __init__(self, c):
        self.c = list(c) + [0] * (6 - len(c))

    @staticmethod
    def const(x):
        return Jet([x])

    @staticmethod
    def lift(x):
        return x if isinstance(x, Jet) else Jet([x])

    def __add__(self, o):
        o = Jet.lift(o)
        return Jet([a + b for a, b in zip(self.c, o.c)])
    __radd__ = __add__

    def __neg__(self):
        return Jet([-a for a in self.c])

    def __sub__(self, o):
        return self + (-Jet.lift(o))

    def __rsub__(self, o):
        return Jet.lift(o) - self

    def __mul__(self, o):
        if not isinstance(o, Jet):
            return Jet([a * o for a in self.c])
        out = [0] * 6
        for i, j, k in _TABLE:
            a, b = self.c[i], o.c[j]
            if _zero(a) or _zero(b):
                continue
            out[k] = out[k] + a * b
        return Jet(out)
    __rmul__ = __mul__

    def _compose(self, f0, f1, f2):
        d = Jet([0] + self.c[1:])
        d2 = d * d
        return Jet.const(f0) + d * f1 + d2 * (f2 / 2)

    def exp(self):
        e = dexp(self.c[0])
        return self._compose(e, e, e)

    def log(self):
        x = self.c[0]
        return self._compose(dlog(x), 1 / x, -1 / (x * x))

    def __pow__(self, p):
        x = self.c[0]
        if isinstance(p, int):
            p_ = p
        else:
            p_ = mp.mpf(p)
        return self._compose(x**p_, p_ * x**(p_ - 1), p_ * (p_ - 1) * x**(p_ - 2))

    def __truediv__(self, o):
        if not isinstance(o, Jet):
            return Jet([a / o for a in self.c])
        return self * o**(-1)

    def __rtruediv__(self, o):
        return Jet.lift(o) * self**(-1)

    def shift_dr(self):
        """dr * self (truncated): the jet of an antiderivative in r with zero constant."""
        c = self.c
        # dr*(c0 + c1 dr + c2 dz) -> c0 dr + c1 dr^2 + c2 dr dz ; then halve the dr^2 term for integration
        return Jet([0, c[0], 0, c[1] / 2, c[2], 0])

    def partials(self):
        c = self.c
        return (c[0], c[1], c[2], 2 * c[3], c[4], 2 * c[5])


def jlog(x):
    return x.log() if isinstance(x, Jet) else dlog(x)


def jexp(x):
    return x.exp() if isinstance(x, Jet) else dexp(x)


def jdr(f):
    """d/dr of a jet (degree drops by one; the result is exact to degree 1)."""
    c = f.c
    return Jet([c[1], 2 * c[3], c[4], 0, 0, 0])


def jdz(f):
    c = f.c
    return Jet([c[2], c[4], 2 * c[5], 0, 0, 0])
