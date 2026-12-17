"""Signed multigraph contractions with distinguished derivative and Riemann slots."""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from itertools import permutations, product, combinations, groupby
from pathlib import Path
from math import prod

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                  # the verification directory
ACTION = ROOT/'input/action'            # derivation conventions, written by setup_action.py
ABC = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
# Each letter denotes two occurrences. A free vector has an extra V: slot.
BLOCKS = {'R':(2,2),'D':(1,4),'G':(4,),'E':(11,),'C':(3,),'U':(2,4),
          'V':(1,),'L':(1,2,2),'F':(3,),'P':(2,), 'O':(4,),'W':(8,), 'Z':(2,2), 'T':(1,1,4)}
SYMMETRIC = {'P','Z'}


def action_input():
    """scripts/action_input.py, loaded by path (checks input/action/ before it is read; runs/ for output)."""
    import importlib.util
    import sys as _sys
    name = 'verification_action_input'
    if name not in _sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / 'action_input.py')
        mod = importlib.util.module_from_spec(spec)
        _sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return _sys.modules[name]


def read(name, folder=ACTION):
    if folder == ACTION:
        action_input().require_action()
    for line in (folder/(name+'.txt')).read_text().splitlines():
        if line and not line.startswith('#'):
            c,*f = line.split()
            yield Q(c.replace('//','/')),tuple(f)


def parity(seq):
    return (-1)**sum(a>b for a,b in combinations(seq,2))


def parts(field):
    typ,s = field.split(':')
    assert sum(BLOCKS[typ])==len(s)
    out = []
    for n in BLOCKS[typ]:
        out.append(s[:n])
        s = s[n:]
    return typ,tuple(out)


def classify(objects):
    table = {s:i for i,s in enumerate(sorted(set(objects)))}
    return [table[s] for s in objects]


@lru_cache(30000)
def canon(fields):
    fs = [parts(f) for f in fields]
    ids, groups, links = [],[],defaultdict(list)
    for t,blocks in fs:
        for j,b in enumerate(blocks):
            if len(set(b))<len(b) and t not in SYMMETRIC:
                return (),0
            if t in ('R','L','Z') and j>=len(blocks)-2:
                branch = 'pair'
            else:
                branch = str(j)
            ids.append((t,branch))
            groups.append(b)
            for a in b:
                links[a].append(len(groups)-1)
    assert all(len(v)==2 for v in links.values()),fields
    # Connections within each tensor carry no contraction index.
    internal = [[] for _ in ids]
    pos = 0
    for t,blocks in fs:
        for i in range(pos,pos+len(blocks)):
            internal[i] = [j for j in range(pos,pos+len(blocks)) if i!=j]
        pos += len(blocks)
    edges = [[sum(links[a])-i for a in b] for i,b in enumerate(groups)]
    # Parallel links joining symmetric and alternating slots vanish.
    for i,adj in enumerate(edges):
        if ids[i][0] in SYMMETRIC and len(adj)!=len(set(adj)):
            if any(ids[j][0] not in SYMMETRIC and adj.count(j)>1 for j in adj):
                return (),0
    col = classify(ids)
    def refine(col):
        while True:
            lab = [(col[i],tuple(sorted(col[j] for j in internal[i])),
                    tuple(sorted(col[j] for j in edges[i]))) for i in range(len(ids))]
            updated = classify(lab)
            if updated==col:
                return col
            col = updated

    def orderings(col):
        col = refine(col)
        if len(set(col))==len(col):
            yield sorted(range(len(ids)),key=col.__getitem__)
            return
        classes = Counter(col)
        _,chosen = min((n,c) for c,n in classes.items() if n>1)
        for i,c in enumerate(col):
            if c==chosen:
                yield from orderings(col[:i]+[len(ids)]+col[i+1:])

    best = None
    for order in orderings(col):
        inv = {v:i for i,v in enumerate(order)}
        key = tuple((ids[i],tuple(sorted(inv[j] for j in internal[i])),
                     tuple(sorted(inv[j] for j in edges[i]))) for i in order)
        if best is not None and key>best:
            continue
        table,blocks,h = {},{},1
        for i in order:
            pairs = [(inv[j],a) for j,a in zip(edges[i],groups[i])]
            if ids[i][0] not in SYMMETRIC:
                h *= parity(pairs)
            blocks[i] = ''.join(table.setdefault(a,ABC[len(table)]) for j,a in sorted(pairs))
        if key==best:
            if h!=sgn:
                return (),0
            continue
        best,sgn = key,h
        seen = set()
        out = []
        for i in order:
            if i in seen:
                continue
            sub = [i]+internal[i]
            seen.update(sub)
            sub.sort(key=lambda j:(ids[j][1],inv[j]))
            out.append(ids[i][0]+':'+''.join(blocks[j] for j in sub))
        result = tuple(out)
    return result,sgn


def collect(items):
    out = Counter()
    for c,f in items:
        if c:
            k,h = canon(tuple(f))
            if h:
                out[k] += h*c
    return Counter({k:v for k,v in out.items() if v})


def printed(d):
    return ''.join(f"{str(v):>24}  {' '.join(k)}\n" for k,v in sorted(d.items()) if v)


def stats(d):
    from math import lcm
    return (len(d),str(max(map(abs,d.values()),default=0)),
            lcm(*(Q(c).denominator for c in d.values())))


def fresh(fs,n):
    used = set(''.join(f[2:] for f in fs))
    return ''.join(a for a in ABC if a not in used)[:n]
