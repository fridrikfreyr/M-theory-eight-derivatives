"""stu_quad.py -- quadrature on the simplex x_a = mu_a^2 (uniform measure = prod mu dOmega_3) for the STU horizons.

The local density times Dt^(2/3) is a rational function of x with powers of Dt = sum X_a x_a in the denominator, so the
rule integrates along the level sets of Dt: on each level set the integrand is polynomial (Gauss-Legendre exact),
across them it is analytic with its nearest singularity at Dt = 0, outside [min X, max X].

  rule2(Xa, Xb, Xs, nd, ny)  two equal scalars (A16): triangle in (x_a, x_b), s = 1 - x_a - x_b carries the weight s
                             (length of the segment x2 + x4 = s); returns nodes (x_a, x_b, s) and weights normalized to
                             the average <f> = int f s / int s.
All arithmetic in mpmath at the working precision.
"""
import mpmath as mp


def gl(n):
    """Gauss-Legendre nodes and weights on [0, 1] at the working precision."""
    xs, ws = [], []
    for k in range(1, n + 1):
        x = mp.cos(mp.pi * (k - mp.mpf(1) / 4) / (n + mp.mpf(1) / 2))
        for _ in range(100):
            p0, p1 = mp.mpf(1), x
            for j in range(2, n + 1):
                p0, p1 = p1, ((2 * j - 1) * x * p1 - (j - 1) * p0) / j
            dp = n * (x * p1 - p0) / (x * x - 1)
            dx = p1 / dp
            x -= dx
            if abs(dx) < mp.mpf(10) ** (-mp.mp.dps + 5):
                break
        p0, p1 = mp.mpf(1), x
        for j in range(2, n + 1):
            p0, p1 = p1, ((2 * j - 1) * x * p1 - (j - 1) * p0) / j
        dp = n * (x * p1 - p0) / (x * x - 1)
        xs.append((1 - x) / 2)
        ws.append(1 / ((1 - x * x) * dp * dp))
    return xs, ws


def rule2(Xa, Xb, Xs, nd, ny):
    """Nodes (x_a, x_b, s) and weights w with sum w f(node) ~ int_T f s dA / int_T s dA, T the triangle
    x_a, x_b >= 0, x_a + x_b <= 1, s = 1 - x_a - x_b; Dt = Xa x_a + Xb x_b + Xs s."""
    V = [((mp.mpf(1), mp.mpf(0)), Xa), ((mp.mpf(0), mp.mpf(1)), Xb), ((mp.mpf(0), mp.mpf(0)), Xs)]
    V.sort(key=lambda t: t[1])
    (A, va), (B, vb), (C, vc) = V

    def on(P, vp, Q, vq, d):
        r = (d - vp) / (vq - vp)
        return (P[0] + r * (Q[0] - P[0]), P[1] + r * (Q[1] - P[1])), ((Q[0] - P[0]) / (vq - vp), (Q[1] - P[1]) / (vq - vp))

    xd, wd = gl(nd)
    xy, wy = gl(ny)
    nodes, wts = [], []
    for lo, hi, e1f in ((va, vb, lambda d: on(A, va, B, vb, d)), (vb, vc, lambda d: on(B, vb, C, vc, d))):
        if hi - lo < mp.mpf(10) ** (-mp.mp.dps + 10):
            continue
        for td, w1 in zip(xd, wd):
            d = lo + (hi - lo) * td
            (e1, de1) = e1f(d)
            (e2, de2) = on(A, va, C, vc, d)
            for ty, w2 in zip(xy, wy):
                x = (e1[0] + ty * (e2[0] - e1[0]), e1[1] + ty * (e2[1] - e1[1]))
                dxd = (de1[0] + ty * (de2[0] - de1[0]), de1[1] + ty * (de2[1] - de1[1]))
                dxy = (e2[0] - e1[0], e2[1] - e1[1])
                J = abs(dxd[0] * dxy[1] - dxd[1] * dxy[0])
                s = 1 - x[0] - x[1]
                nodes.append((x[0], x[1], s))
                wts.append(w1 * w2 * (hi - lo) * J * s * 6)       # int_T s dA = 1/6
    return nodes, wts


def _tri_rule(n):
    """Collapsed Gauss-Legendre rule on the reference triangle {a, b >= 0, a + b <= 1}: (a, b, weight), area 1/2."""
    xu, wu = gl(n)
    out = []
    for u, w1 in zip(xu, wu):
        for v, w2 in zip(xu, wu):
            out.append((u, (1 - u) * v, w1 * w2 * (1 - u)))
    return out


def rule3(X, nd, nt):
    """Nodes x = (x1, x2, x3, x4) and weights w with sum w f(x) ~ the uniform average over the 3-simplex, integrating
    along the level sets of Dt = sum X_a x_a: three pieces between the sorted vertex values; the cross-section is a
    triangle, a quadrilateral (two triangles) or a triangle, each with a collapsed Gauss rule of order nt."""
    order = sorted(range(4), key=lambda i: X[i])
    v = [X[i] for i in order]
    E = [[mp.mpf(int(i == j)) for j in range(4)] for i in range(4)]

    def cut(i, j, d):                                   # point on the edge e_i e_j where Dt = d, and its d-derivative
        r = (d - X[i]) / (X[j] - X[i])
        P = [E[i][k] + r * (E[j][k] - E[i][k]) for k in range(4)]
        dP = [(E[j][k] - E[i][k]) / (X[j] - X[i]) for k in range(4)]
        return P, dP
    a, b, c, e = order
    pieces = [(v[0], v[1], lambda d: [[cut(a, b, d), cut(a, c, d), cut(a, e, d)]]),
              (v[1], v[2], lambda d: [[cut(a, c, d), cut(a, e, d), cut(b, e, d)],
                                      [cut(a, c, d), cut(b, e, d), cut(b, c, d)]]),
              (v[2], v[3], lambda d: [[cut(a, e, d), cut(b, e, d), cut(c, e, d)]])]
    xd, wd = gl(nd)
    tri = _tri_rule(nt)
    nodes, wts = [], []
    for lo, hi, polys in pieces:
        if hi - lo < mp.mpf(10) ** (-mp.mp.dps + 10):
            continue
        for td, w1 in zip(xd, wd):
            d = lo + (hi - lo) * td
            for (P0, dP0), (P1, dP1), (P2, dP2) in polys(d):
                for (sa, sb, w2) in tri:
                    x = [P0[k] + sa * (P1[k] - P0[k]) + sb * (P2[k] - P0[k]) for k in range(4)]
                    dxd = [dP0[k] + sa * (dP1[k] - dP0[k]) + sb * (dP2[k] - dP0[k]) for k in range(4)]
                    dxa = [P1[k] - P0[k] for k in range(4)]
                    dxb = [P2[k] - P0[k] for k in range(4)]
                    J = abs(mp.det(mp.matrix([dxd[:3], dxa[:3], dxb[:3]])))     # volume element in (x1, x2, x3)
                    nodes.append(x)
                    wts.append(w1 * w2 * (hi - lo) * J * 6)                         # simplex volume 1/6
    return nodes, wts


def hermite_genocchi(X, k):
    """Exact uniform average of Dt^-k over the 3-simplex (k > 3): 3! [X1..X4] g with g''' = z^-k."""
    g = lambda z: z ** (3 - k) / ((1 - k) * (2 - k) * (3 - k))
    dd = 0
    for i in range(4):
        den = 1
        for j in range(4):
            if j != i:
                den *= X[i] - X[j]
        dd += g(X[i]) / den
    return 6 * dd


if __name__ == '__main__':
    mp.mp.dps = 40
    Xa, Xb, Xs = mp.mpf('1.8'), mp.mpf('0.54'), mp.mpf('1.01')
    for nd, ny in ((6, 6), (10, 10)):
        nodes, w = rule2(Xa, Xb, Xs, nd, ny)
        f = lambda x: (Xa * x[0] + Xb * x[1] + Xs * x[2]) ** (-mp.mpf(22) / 3) * (1 + x[0] ** 3 * x[1] ** 4 + x[2] ** 5)
        print(nd, ny, len(nodes), mp.nstr(sum(w) - 1, 3), mp.nstr(sum(wi * f(x) for x, wi in zip(nodes, w)), 30))
