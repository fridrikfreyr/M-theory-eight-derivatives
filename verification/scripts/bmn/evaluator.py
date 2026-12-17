"""evaluator.py -- exact evaluation of the operators of the action (input/action/) on sparse frame tensors.

Tensors are dicts {index tuple: Fraction} in an orthonormal frame with lower indices, Lorentzian
eta = diag(-1, +1, ..., +1) (index 0 is time).  A monomial ('R:abcd', 'G:abcd', 'D:abcde') is
contracted letter by letter with eta (each repeated letter contributes eta(i) = -1 for i = 0).
Contraction is pairwise over shared letters (sparse, exact).  No epsilon factors are needed at
the order used here (order mu^2 has no parity-odd term), so 'E:' and 'C:' factors are refused.

Used only for constant tensors (the background curvature in the static frame and unit
perturbations of it); numerical radial profiles never enter here.
"""
import hashlib
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]                # the verification directory
ACTION = ROOT / 'input/action'    # derivation conventions, written by setup_action.py; checked before the first read
SLOTS = {'R': 4, 'G': 4, 'D': 5}


def _action_input():
    """scripts/action_input.py, loaded by path (the checks of input/action/ before it is read)."""
    import importlib.util
    import sys as _sys
    name = 'verification_action_input'
    if name not in _sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / 'action_input.py')
        mod = importlib.util.module_from_spec(spec)
        _sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return _sys.modules[name]


def file_hash(name):
    _action_input().require_action()
    return hashlib.sha256((ACTION / (name + '.txt')).read_bytes()).hexdigest()


def weights():
    _action_input().require_action()
    w = {}
    for line in (ACTION / 'weights.txt').read_text().splitlines():
        if line.startswith('#') or not line.strip():
            continue
        name, val = line.split()
        w[name] = Fraction(val)
    return w


def read(name):
    _action_input().require_action()
    out = []
    for line in (ACTION / (name + '.txt')).read_text().splitlines():
        if line.startswith('#') or not line.strip():
            continue
        c, *fs = line.split()
        facs = []
        for f in fs:
            t, letters = f.split(':')
            if t not in SLOTS:
                raise ValueError('factor type %s not supported here' % t)
            assert len(letters) == SLOTS[t]
            facs.append((t, letters))
        out.append((Fraction(c.replace('//', '/')), facs))
    return out


def eta(i):
    return -1 if i == 0 else 1


def _self_trace(T, letters):
    """Contract repeated letters inside one factor."""
    seen = {}
    for k, l in enumerate(letters):
        seen.setdefault(l, []).append(k)
    pairs = [v for v in seen.values() if len(v) == 2]
    if not pairs:
        return T, letters
    keep = [k for k, l in enumerate(letters) if len(seen[l]) == 1]
    out = {}
    for idx, val in T.items():
        ok = True
        sgn = 1
        for a, b in pairs:
            if idx[a] != idx[b]:
                ok = False
                break
            sgn *= eta(idx[a])
        if not ok:
            continue
        key = tuple(idx[k] for k in keep)
        out[key] = out.get(key, 0) + sgn * val
    out = {k: v for k, v in out.items() if v != 0}
    return out, ''.join(letters[k] for k in keep)


def _contract(A, la, B, lb):
    shared = [l for l in la if l in lb]
    ia = [la.index(l) for l in shared]
    ib = [lb.index(l) for l in shared]
    ra = [k for k, l in enumerate(la) if l not in shared]
    rb = [k for k, l in enumerate(lb) if l not in shared]
    index = {}
    for idx, val in B.items():
        key = tuple(idx[k] for k in ib)
        index.setdefault(key, []).append((tuple(idx[k] for k in rb), val))
    out = {}
    for idx, val in A.items():
        key = tuple(idx[k] for k in ia)
        lst = index.get(key)
        if not lst:
            continue
        sgn = 1
        for i in key:
            sgn *= eta(i)
        ka = tuple(idx[k] for k in ra)
        for kb, vb in lst:
            k = ka + kb
            out[k] = out.get(k, 0) + sgn * val * vb
    out = {k: v for k, v in out.items() if v != 0}
    return out, ''.join(la[k] for k in ra) + ''.join(lb[k] for k in rb)


def monomial(facs, tensors):
    """facs: list of (type, letters); tensors: list of dicts, one per factor (same order)."""
    items = []
    for (t, letters), T in zip(facs, tensors):
        T2, l2 = _self_trace(T, letters)
        items.append((T2, l2))
    while len(items) > 1:
        best = None
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                s = len(set(items[i][1]) & set(items[j][1]))
                cost = len(items[i][0]) * len(items[j][0])
                key = (-s, cost)
                if best is None or key < best[0]:
                    best = (key, i, j)
        _, i, j = best
        T, l = _contract(items[i][0], items[i][1], items[j][0], items[j][1])
        T, l = _self_trace(T, l)
        items = [it for k, it in enumerate(items) if k not in (i, j)] + [(T, l)]
    T, l = items[0]
    assert l == ''
    return T.get((), Fraction(0))


def operator(name, tens):
    """tens: dict type -> tensor (same tensor for every factor of that type)."""
    tot = Fraction(0)
    for c, facs in read(name):
        tot += c * monomial(facs, [tens[t] for t, _ in facs])
    return tot


def operator_linear(name, base, pert, which):
    """Derivative of the operator along pert in the factors of type `which` (multilinear), others at base."""
    tot = Fraction(0)
    for c, facs in read(name):
        pos = [k for k, (t, _) in enumerate(facs) if t == which]
        for k in pos:
            ts = [pert[t] if kk == k else base[t] for kk, (t, _) in enumerate(facs)]
            tot += c * monomial(facs, ts)
    return tot


def operator_bilinear(name, base, p1, p2, which):
    """Symmetric bilinear part in the factors of type `which` (exactly two such factors per monomial):
    returns sum over ordered placements of (p1, p2) in the two slots, i.e. O(p1 + p2) - O(p1) - O(p2)."""
    tot = Fraction(0)
    for c, facs in read(name):
        pos = [k for k, (t, _) in enumerate(facs) if t == which]
        assert len(pos) == 2, (name, facs)
        for a, b in ((pos[0], pos[1]), (pos[1], pos[0])):
            ts = []
            for kk, (t, _) in enumerate(facs):
                if kk == a:
                    ts.append(p1)
                elif kk == b:
                    ts.append(p2)
                else:
                    ts.append(base[t])
            tot += c * monomial(facs, ts)
    return tot


def riemann_from_sectional(K):
    """K: dict {(a, b): value} for a < b, sectional components R_abab; returns full dict with symmetries."""
    R = {}
    for (a, b), v in K.items():
        v = Fraction(v)
        if v == 0:
            continue
        R[(a, b, a, b)] = v
        R[(b, a, b, a)] = v
        R[(a, b, b, a)] = -v
        R[(b, a, a, b)] = -v
    return R
