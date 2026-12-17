"""quad.py -- Gauss-Legendre nodes and weights on [a, b] at the working precision (Newton on P_n)."""
import functools
import mpmath as mp


@functools.lru_cache(maxsize=None)
def _gl(n, dps):
    xs, ws = [], []
    for i in range(1, n + 1):
        x = mp.cos(mp.pi * (i - mp.mpf(1) / 4) / (n + mp.mpf(1) / 2))
        for _ in range(100):
            p0, p1 = mp.mpf(1), x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1)
            dx = p1 / dp
            x -= dx
            if abs(dx) < mp.mpf(10)**(-dps - 5):
                break
        p0, p1 = mp.mpf(1), x
        for k in range(2, n + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = n * (x * p1 - p0) / (x * x - 1)
        xs.append(x)
        ws.append(2 / ((1 - x * x) * dp * dp))
    return xs, ws


def gauss_legendre(n, a=0, b=1):
    xs, ws = _gl(n, mp.mp.dps)
    a, b = mp.mpf(a), mp.mpf(b)
    h = (b - a) / 2
    return [a + h * (x + 1) for x in xs], [h * w for w in ws]
