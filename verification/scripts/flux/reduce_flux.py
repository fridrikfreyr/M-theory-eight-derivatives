"""Contract a simple G by the determinant identity. Uppercase means restricted."""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, permutations
from math import factorial, prod
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]                # the verification directory
ACTION = ROOT / 'input/action'    # derivation conventions, written by setup_action.py; checked before the first read


def action_input():
    """scripts/action_input.py, loaded by path (checks input/action/ before it is read; supplied inputs; runs/)."""
    import importlib.util
    import sys as _sys
    name = 'verification_action_input'
    if name not in _sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / 'action_input.py')
        mod = importlib.util.module_from_spec(spec)
        _sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return _sys.modules[name]


def terms(name):
    action_input().require_action()
    for line in (ACTION / (name + '.txt')).read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        c, *fields = line.split()
        assert all(x[0] in 'RG' for x in fields)
        yield (Q(c.replace('//', '/')), tuple(x[2:] for x in fields if x[0]=='R'),
               tuple(x[2:] for x in fields if x[0]=='G'))


def sign(seq):
    return (-1)**sum(a > b for a,b in combinations(seq, 2))


def contract(rs, gs, c):
    if not gs:
        yield rs, c
        return
    if any(len(set(g)) < 4 for g in gs):
        return
    i,j = max(combinations(range(len(gs)),2),
              key=lambda ij: len(set(gs[ij[0]]) & set(gs[ij[1]])))
    a,b = gs[i],gs[j]
    common = sorted(set(a) & set(b))
    x,y = [u for u in a if u not in common], [v for v in b if v not in common]
    for p in permutations(y):
        k = factorial(len(common))*sign(a)*sign(b)*sign(common+x)*sign(common+list(p))
        table = str.maketrans(''.join(x+list(p)), ''.join(x+x).upper())
        new_g = tuple(g.translate(table) for h,g in enumerate(gs) if h not in (i,j))
        new_r = tuple(r.translate(table) for r in rs)
        if all(len(r)!=4 or (r[0]!=r[1] and r[2]!=r[3]) for r in new_r):
            yield from contract(new_r, new_g, k*c)


def raw(name):
    total = Counter()
    for c,rs,gs in terms(name):
        for fields,w in contract(rs,gs,c):
            total[fields] += w
    return {k:v for k,v in total.items() if v}


def orientations(r):
    for a,b in [(r[:2],r[2:]),(r[2:],r[:2])]:
        for x in (1,-1):
            for y in (1,-1):
                yield a[::x]+b[::y], x*y


def normalize(word):
    t = {}
    for s in word:
        if s not in t:
            letter = chr(97+len(t))
            t[s] = letter.upper() if s.isupper() else letter
    return word.translate(str.maketrans(t))


def canon(rs):
    from itertools import product
    return min((normalize(''.join(v[0] for v in perm)), prod_sign)
               for legs in product(*(orientations(r) for r in rs))
               for prod_sign in [prod(v[1] for v in legs)]
               for perm in permutations(legs))


def reduced(d):
    out=Counter()
    for rs,c in d.items():
        name,k=canon(rs)
        out[name]+=k*c
    return {k:v for k,v in sorted(out.items()) if v}
