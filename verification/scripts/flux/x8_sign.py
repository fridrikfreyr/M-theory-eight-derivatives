"""Sign of X_8 against the Pontryagin forms, in exact rational arithmetic.

Checks, standard library only (fractions), one core, seconds, < 30 MB:

1. Matrix identity.  For random rational antisymmetric matrices M (Euclidean,
   d = 8 and 11) and for M = eta.A with A antisymmetric (Lorentzian, d = 11),
   the coefficients of det(1 + t M) = 1 + c2 t^2 + c4 t^4 + ... are obtained by
   exact Gaussian elimination at d+1 rational values of t and Lagrange
   interpolation (no trace identity is used).  With p1 = c2/(2 pi)^2 and
   p2 = c4/(2 pi)^4 (total Pontryagin form det(1 + R/2pi)) the script checks
       c2 = -tr M^2 / 2,     c4 = [ (tr M^2)^2 - 2 tr M^4 ] / 8,
   i.e. p1 = -tr R^2/(8 pi^2), p2 = [(tr R^2)^2 - 2 tr R^4]/(128 pi^4), and
       P := tr M^4/192 - (tr M^2)^2/768 = -(1/48) (c4 - c2^2/4),
   i.e. (2pi)^-4 [tr R^4/192 - (tr R^2)^2/768] = -(1/48)(p2 - p1^2/4).
   Control: the same comparison with +(1/48) must fail.

2. A manifold.  Fubini-Study CP^2 and CP^4 (holomorphic sectional curvature 4,
   Vol(CP^n) = pi^n/n!), complex orientation.  The top-form coefficients of
   tr R^2 ^ tr R^2, tr R^4 (and tr R^2 on CP^2) are computed from the Riemann
   tensor by summing over all permutations of the eight form indices, so the
   integrals of p1, p2 and of the trace polynomial are exact rationals.  Known:
   p(CP^n) = (1+h^2)^(n+1): int_CP2 p1 = 3; int_CP4 p1^2 = 25, int_CP4 p2 = 10;
   signature (7 p2 - p1^2)/45 = 1.  Hence int_CP4 X_8 = -(1/48)(10 - 25/4) = -5/64.

3. Calabi-Yau fourfold.  With Chern roots (sum zero) the polynomial identity
   -(1/48)(p2 - p1^2/4) = -c4/24, i.e. int X_8 = -chi/24 in the complex
   orientation, checked at random rational roots.

Run from the verification directory:  OPENBLAS_NUM_THREADS=1 python3 -B scripts/flux/x8_sign.py
"""
from fractions import Fraction as F
from itertools import permutations
import random

random.seed(20261214)


def matmul(A, B):
    n = len(A)
    return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def tr(A):
    return sum(A[i][i] for i in range(len(A)))


def det(A):
    A = [row[:] for row in A]
    n = len(A)
    d = F(1)
    for c in range(n):
        p = next((r for r in range(c, n) if A[r][c] != 0), None)
        if p is None:
            return F(0)
        if p != c:
            A[c], A[p] = A[p], A[c]
            d = -d
        d *= A[c][c]
        for r in range(c + 1, n):
            f = A[r][c] / A[c][c]
            if f:
                for k in range(c, n):
                    A[r][k] -= f * A[c][k]
    return d


def charpoly_coeffs(M):
    """Coefficients a_k of det(1 + t M) = sum_k a_k t^k, by interpolation."""
    n = len(M)
    ts = [F(j + 1) for j in range(n + 1)]
    vals = [det([[(1 if i == j else 0) + t * M[i][j] for j in range(n)] for i in range(n)]) for t in ts]
    # solve the Vandermonde system exactly
    V = [[t ** k for k in range(n + 1)] + [v] for t, v in zip(ts, vals)]
    m = n + 1
    for c in range(m):
        p = next(r for r in range(c, m) if V[r][c] != 0)
        V[c], V[p] = V[p], V[c]
        for r in range(m):
            if r != c and V[r][c] != 0:
                f = V[r][c] / V[c][c]
                V[r] = [a - f * b for a, b in zip(V[r], V[c])]
    return [V[k][m] / V[k][k] for k in range(m)]


def rand_antisym(n):
    A = [[F(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            x = F(random.randint(-9, 9), random.randint(1, 5))
            A[i][j], A[j][i] = x, -x
    return A


def check_matrix(M, label):
    a = charpoly_coeffs(M)
    M2 = matmul(M, M)
    t2, t4 = tr(M2), tr(matmul(M2, M2))
    c2, c4 = a[2], a[4]
    ok_odd = a[1] == 0 and a[3] == 0
    ok_p1 = c2 == -t2 / 2
    ok_p2 = c4 == (t2 * t2 - 2 * t4) / 8
    P = t4 / 192 - t2 * t2 / 768
    q = c4 - c2 * c2 / 4
    ok_x8 = P == -q / 48
    control = P == q / 48  # must be False
    print(f"{label:28s} odd coeffs 0: {ok_odd}  p1: {ok_p1}  p2: {ok_p2}  "
          f"X8 = -(p2-p1^2/4)/48: {ok_x8}  control (+1/48) holds: {control}")
    return ok_odd and ok_p1 and ok_p2 and ok_x8 and not control


def fs_riemann(n):
    """R[a][b][c][d] = <R(e_c,e_d) e_b, e_a> for Fubini-Study on CP^n, real dim 2n."""
    D = 2 * n
    J = [[0] * D for _ in range(D)]  # J e_{2i} = e_{2i+1}, J e_{2i+1} = -e_{2i}
    for i in range(n):
        J[2 * i + 1][2 * i] = 1
        J[2 * i][2 * i + 1] = -1
    e = [[1 if i == j else 0 for i in range(D)] for j in range(D)]
    dot = lambda u, v: sum(x * y for x, y in zip(u, v))
    Jv = lambda v: [sum(J[i][k] * v[k] for k in range(D)) for i in range(D)]

    def R(X, Y, Z):
        JX, JY, JZ = Jv(X), Jv(Y), Jv(Z)
        out = [0] * D
        for i in range(D):
            out[i] = (dot(Y, Z) * X[i] - dot(X, Z) * Y[i] + dot(JY, Z) * JX[i]
                      - dot(JX, Z) * JY[i] + 2 * dot(X, JY) * JZ[i])
        return out

    Rt = [[[[0] * D for _ in range(D)] for _ in range(D)] for _ in range(D)]
    for c in range(D):
        for d in range(D):
            for b in range(D):
                v = R(e[c], e[d], e[b])
                for a in range(D):
                    Rt[a][b][c][d] = v[a]
    return Rt


def perm_sign(p):
    s, p, seen = 1, list(p), [False] * len(p)
    for i in range(len(p)):
        if not seen[i]:
            j, L = i, 0
            while not seen[j]:
                seen[j] = True
                j = p[j]
                L += 1
            if L % 2 == 0:
                s = -s
    return s


def top_coefficients(Rt, D):
    """Coefficients of vol in tr R^2 (D=4) or tr R^4, (tr R^2)^2 (D=8)."""
    Rm = {(c, d): [[Rt[a][b][c][d] for b in range(D)] for a in range(D)]
          for c in range(D) for d in range(D)}
    if D == 4:
        s = 0
        for p in permutations(range(4)):
            s += perm_sign(p) * tr(matmul(Rm[p[0], p[1]], Rm[p[2], p[3]]))
        return {"trR2": F(s, 4)}
    s4 = s22 = 0
    for p in permutations(range(8)):
        sg = perm_sign(p)
        A, B, C, E = Rm[p[0], p[1]], Rm[p[2], p[3]], Rm[p[4], p[5]], Rm[p[6], p[7]]
        AB, CE = matmul(A, B), matmul(C, E)
        s4 += sg * tr(matmul(AB, CE))
        s22 += sg * tr(AB) * tr(CE)
    return {"trR4": F(s4, 16), "trR2sq": F(s22, 16)}


def main():
    ok = True
    print("1. matrix identity (exact rationals)")
    for n in (8, 11):
        ok &= check_matrix(rand_antisym(n), f"Euclidean antisym d={n}")
    eta = [[(-1 if i == 0 else 1) if i == j else 0 for j in range(11)] for i in range(11)]
    ok &= check_matrix(matmul(eta, rand_antisym(11)), "Lorentzian eta.A d=11")

    print("2. Fubini-Study, complex orientation; integrals carry pi^{-2k} * Vol")
    # CP^2: int p1 = -(1/8 pi^2) * coef * pi^2/2 = -coef/16
    c = top_coefficients(fs_riemann(2), 4)
    p1_cp2 = -c["trR2"] / 16
    print(f"   CP^2: int p1 = {p1_cp2}  (expected 3)")
    ok &= p1_cp2 == 3
    # CP^4: Vol = pi^4/24.  int p1^2 = (1/64 pi^4) coef(trR2^2) pi^4/24, etc.
    c = top_coefficients(fs_riemann(4), 8)
    p1sq = c["trR2sq"] / 64 / 24
    p2 = (c["trR2sq"] - 2 * c["trR4"]) / 128 / 24
    x8 = (c["trR4"] / 192 - c["trR2sq"] / 768) / 16 / 24  # (2pi)^-4 * pi^4/24
    sig = (7 * p2 - p1sq) / 45
    print(f"   CP^4: int p1^2 = {p1sq} (25), int p2 = {p2} (10), signature = {sig} (1), "
          f"int (2pi)^-4[trR^4/192-(trR^2)^2/768] = {x8} (-5/64)")
    ok &= p1sq == 25 and p2 == 10 and sig == 1 and x8 == F(-5, 64)
    ok &= x8 != F(5, 64)

    print("3. Calabi-Yau fourfold, Chern roots with sum zero")
    for _ in range(5):
        y = [F(random.randint(-20, 20), random.randint(1, 7)) for _ in range(3)]
        y.append(-sum(y))
        e = lambda k: sum(__import__("math").prod(s) for s in __import__("itertools").combinations(y, k))
        c2, c4 = e(2), e(4)
        # p(T + Tbar) = prod (1 + y_i^2): p1 = sum y^2, p2 = sum_{i<j} y_i^2 y_j^2
        P1 = sum(v * v for v in y)
        P2 = sum(y[i] ** 2 * y[j] ** 2 for i in range(4) for j in range(i + 1, 4))
        X = -(P2 - P1 * P1 / 4) / 48
        ok &= X == -c4 / 24 and P1 == -2 * c2
    print(f"   X_8 = -c4/24 and p1 = -2 c2 at 5 random points: {ok}")
    print("ALL PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
