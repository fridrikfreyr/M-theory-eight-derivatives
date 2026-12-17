"""dual.py -- numbers a + b eps with eps^2 = 0 (eps = s^2, the order of the metric deformation), mpmath entries."""
import mpmath as mp


class Dual:
    __slots__ = ('a', 'b')

    def __init__(self, a, b=0):
        self.a = mp.mpf(a) if not isinstance(a, mp.mpf) else a
        self.b = mp.mpf(b) if not isinstance(b, mp.mpf) else b

    @staticmethod
    def lift(x):
        return x if isinstance(x, Dual) else Dual(x, 0)

    def __add__(self, o):
        o = Dual.lift(o)
        return Dual(self.a + o.a, self.b + o.b)
    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.a, -self.b)

    def __sub__(self, o):
        o = Dual.lift(o)
        return Dual(self.a - o.a, self.b - o.b)

    def __rsub__(self, o):
        return Dual.lift(o) - self

    def __mul__(self, o):
        if not isinstance(o, Dual):
            return Dual(self.a * o, self.b * o)
        return Dual(self.a * o.a, self.a * o.b + self.b * o.a)
    __rmul__ = __mul__

    def __truediv__(self, o):
        if not isinstance(o, Dual):
            return Dual(self.a / o, self.b / o)
        return Dual(self.a / o.a, (self.b * o.a - self.a * o.b) / o.a**2)

    def __rtruediv__(self, o):
        return Dual.lift(o) / self

    def __pow__(self, p):
        if isinstance(p, Dual):
            raise TypeError
        p = mp.mpf(p) if not isinstance(p, (int,)) else p
        return Dual(self.a**p, p * self.a**(p - 1) * self.b)

    def exp(self):
        e = mp.exp(self.a)
        return Dual(e, e * self.b)

    def log(self):
        return Dual(mp.log(self.a), self.b / self.a)

    def sqrt(self):
        s = mp.sqrt(self.a)
        return Dual(s, self.b / (2 * s))

    def __repr__(self):
        return 'Dual(%s, %s)' % (mp.nstr(self.a, 12), mp.nstr(self.b, 12))


def dexp(x):
    return x.exp() if isinstance(x, Dual) else mp.exp(x)


def dlog(x):
    return x.log() if isinstance(x, Dual) else mp.log(x)


def dsqrt(x):
    return x.sqrt() if isinstance(x, Dual) else mp.sqrt(x)
