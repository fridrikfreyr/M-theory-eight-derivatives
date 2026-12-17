"""sevaluate.py -- every operator of the action on Euclidean frame tensors that are truncated power series in c.

Tensors have shape (K, 11, ..., 11): axis 0 is the order in c (0..K-1).  Every pairwise contraction is the truncated
product of series (sum over i + j = n of matrix products), in float64.  Contraction plans, epsilon packing and the
operator files are those of scripts/fourd/evaluate.py (plans by dynamic programming under a memory cap).

Euclidean rule (from the continuation T_L = i^z T_E of a tensor with z time indices, conventions of app:conventions):
contractions are plain sums; an E-monomial (numerical symbol eps^{0..10} = +1) contributes i times its plain-sum value,
so that I_E = -b1 T_M2 int sqrt(g) [L_even + i L_odd].  The background four-form is G = i H with H real; a monomial
with nG factors of G or nabla G and e = 0, 1 epsilons is i^(nG + e) times its value on H.  i^(nG+e) is real for every
monomial of the action (checked in sign()).
"""
import itertools
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'fourd'))
import evaluate as ev  # noqa: E402

D = 11


def sign(fs):
    nG = sum(1 for f in fs if f[0] in 'GDC')     # C (the potential) is i times real as well
    e = sum(1 for f in fs if f[0] == 'E')
    k = (nG + e) % 4
    assert k in (0, 2), ('imaginary monomial', fs)
    return 1 if k == 0 else -1


def smul(A, B):
    """truncated series product of (K, m, k) and (K, k, n)"""
    K = A.shape[0]
    out = np.zeros((K, A.shape[1], B.shape[2]))
    nzA = [i for i in range(K) if np.any(A[i])]
    nzB = [j for j in range(K) if np.any(B[j])]
    for i in nzA:
        for j in nzB:
            if i + j < K:
                out[i + j] += A[i] @ B[j]
    return out


def _pack(B, lb, K):
    k = len(K)
    rest = [c for c in lb if c not in K]
    Bp = np.transpose(B, [0] + [1 + lb.index(c) for c in K] + [1 + lb.index(c) for c in rest])
    sh = Bp.shape[1 + k:]
    Bf = Bp.reshape((Bp.shape[0], D ** k) + sh)
    out = np.zeros((Bp.shape[0], len(ev.SUBSETS[k])) + sh)
    for sg, flat in ev.pack_index(k):
        out = out + sg * Bf[:, flat]
    return out, rest


def _contract2(A, la, B, lb):
    shared = [c for c in la if c in lb]
    ra = [c for c in la if c not in shared]
    rb = [c for c in lb if c not in shared]
    Ap = np.transpose(A, [0] + [1 + la.index(c) for c in ra] + [1 + la.index(c) for c in shared])
    Bp = np.transpose(B, [0] + [1 + lb.index(c) for c in shared] + [1 + lb.index(c) for c in rb])
    K = A.shape[0]
    sa = Ap.shape[1:1 + len(ra)]
    sk = Ap.shape[1 + len(ra):]
    sb = Bp.shape[1 + len(shared):]
    m, k, n = int(np.prod(sa)), int(np.prod(sk)), int(np.prod(sb))
    out = smul(np.ascontiguousarray(Ap).reshape(K, m, k), np.ascontiguousarray(Bp).reshape(K, k, n))
    return out.reshape((K,) + tuple(sa) + tuple(sb)), ra + rb


def srun(ops, tensors, K):
    key = tuple(ops)
    if key not in ev.PLANS:
        ev.PLANS[key] = ev.make_plan(ops)
    sliced, (best, letters, e) = ev.PLANS[key]
    n = len(ops)

    def leaf(i, fix):
        t, s = ops[i]
        if t == 'E':
            one = np.zeros((K, 1))
            one[0, 0] = 1
            return ('E', list(letters[i]), one)
        A = tensors[t]
        if fix:
            idx = (slice(None),) + tuple(fix[c] if c in fix else slice(None) for c in s)
            A = A[idx]
            s = ''.join(c for c in s if c not in fix)
        if len(letters[i]) < len(s):
            A = np.einsum('Z' + s + '->Z' + ''.join(letters[i]), A)
        return ('T', list(letters[i]), A)

    def evl(mask, fix):
        if mask & (mask - 1) == 0:
            return leaf(mask.bit_length() - 1, fix)
        a, b = best[mask][2]
        A, B = evl(a, fix), evl(b, fix)
        if A[0] == 'T' and B[0] == 'E':
            A, B = B, A
        if A[0] == 'E':
            pk, arr = A[1], A[2]
            rg = A[3] if len(A) > 3 else []
            lb = B[1]
            pos = tuple(j for j, c in enumerate(pk) if c in lb)
            Kl = [pk[j] for j in pos]
            pk2 = [c for c in pk if c not in Kl]
            src, sgn = ev.split_map(len(pk), pos)
            U = arr[:, src]
            U = U * sgn.reshape((1,) + sgn.shape + (1,) * (U.ndim - 3))
            Bk, lbr = _pack(B[2], lb, Kl)
            out, lo = _contract2(U, ['%'] + ['#'] + rg, Bk, ['%'] + lbr)
            j = lo.index('#')
            out = np.moveaxis(out, 1 + j, 1)
            lo = lo[:j] + lo[j + 1:]
            return ('E', pk2, out, lo)
        out, lo = _contract2(A[2], A[1], B[2], B[1])
        return ('T', lo, out)

    tot = np.zeros(K)
    for vals in itertools.product(range(D), repeat=len(sliced)):
        r = evl((1 << n) - 1, dict(zip(sliced, vals)))
        tot += r[2].reshape(K)
    return tot


_TERMS = {}


def terms(name):
    if name not in _TERMS:
        _TERMS[name] = ev.read(name)
    return _TERMS[name]


ALL = ev.CLASSES + ['C_trR4', 'C_trR2sq']


def sevaluate(tensors, K, classes=ev.CLASSES, perturb=None):
    """Per-class series (unit weight as in the files), Euclidean density coefficients:
    value = sum_monomials coeff * i^(nG+e) * contraction(H-tensors), multiplied by i for E-monomials
    (the factor i of the Euclidean rule is included in i^(nG+e) via e).  Returns {class: array(K)} (float64),
    each monomial's series multiplied by its exact coefficient converted to float."""
    out = {}
    for name in classes:
        tot = np.zeros(K)
        for j, (c, fs) in enumerate(terms(name)):
            if perturb and perturb[0] == name and perturb[1] == j:
                c = c * Fraction(perturb[2])
            ops = ev.prepare(fs)
            tot += float(c) * sign(fs) * srun(ops, tensors, K)
        out[name] = tot
    return out


def total(vals, w=None):
    w = w or ev.weights()
    return sum(float(w[k]) * v for k, v in vals.items() if k in w)
