"""forms.py -- exterior algebra on sorted index tuples (dict {sorted tuple: value}), any coefficient ring."""
from frame import perm_sign


def wedge(A, B):
    out = {}
    for ka, va in A.items():
        for kb, vb in B.items():
            if set(ka) & set(kb):
                continue
            s = ka + kb
            k = tuple(sorted(s))
            out[k] = out.get(k, 0) + perm_sign(s) * va * vb
    return {k: v for k, v in out.items() if v != 0}


def add(A, B, s=1):
    out = dict(A)
    for k, v in B.items():
        out[k] = out.get(k, 0) + s * v
    return {k: v for k, v in out.items() if v != 0}


def curvature_forms(R, D):
    """R_ab as 2-forms: {(a,b): {(d,e): R_abde, d<e}}"""
    out = {}
    for (a, b, d, e), v in R.items():
        if d < e:
            out.setdefault((a, b), {})[(d, e)] = v
    return out


def traces(Rf, D):
    """tr R^2 (4-form) and tr R^4 (8-form), R^a_b = R_ab (orthonormal, Euclidean)."""
    def mat_mul(X, Y):
        Z = {}
        for (a, b), x in X.items():
            for c in range(D):
                y = Y.get((b, c))
                if y:
                    Z[(a, c)] = add(Z.get((a, c), {}), wedge(x, y))
        return {k: v for k, v in Z.items() if v}
    R2 = mat_mul(Rf, Rf)
    tr2 = {}
    for a in range(D):
        tr2 = add(tr2, R2.get((a, a), {}))
    R4 = mat_mul(R2, R2)
    tr4 = {}
    for a in range(D):
        tr4 = add(tr4, R4.get((a, a), {}))
    return tr2, tr4, R2
