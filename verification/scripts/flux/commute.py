"""Resolve the curvature dependence by commuting two derivatives on G."""
from collections import Counter
from functools import lru_cache
from itertools import permutations, product, groupby
from math import prod
from sympy import SparseMatrix
from sympy.polys.matrices import DomainMatrix
from reduce_flux import terms, sign, orientations, normalize


@lru_cache(50000)
def canonical(rs, gs):
    """Canonicalize a contraction without Ricci traces."""
    if any(len(set(g)) < 4 for g in rs+gs):
        return '', 0
    sets = list(map(set, gs))
    colors = [sum(len(s & set(r)) for r in rs) for s in sets]
    for _ in range(2):
        desc = [(c, tuple(sorted(colors[j] for j,b in enumerate(sets) for _ in a & b)))
                for a,c in zip(sets, colors)]
        colors = [sorted(set(desc)).index(d) for d in desc]
    groups = [list(permutations(g)) for _,g in groupby(
        sorted(range(len(gs)), key=colors.__getitem__), key=colors.__getitem__)]
    best = None
    for order in product(*groups):
        inds = sum(order, ())
        adj = {a:[] for g in gs for a in g}
        for n,j in enumerate(inds,1):
            for a in gs[j]:
                adj[a].append(n)
        for legs in product(*(orientations(r) for r in rs)):
            for perm in permutations(legs):
                rr = ''.join(r for r,h in perm)
                # R slots point to other R slots or to a G vertex.
                start = tuple(adj[i][0] if i in adj else rr.index(i)-len(rr)
                              if rr.index(i)!=j else rr.rindex(i)-len(rr)
                              for j,i in enumerate(rr))
                if best and start > best[:len(rr)]:
                    continue
                h = prod(s for r,s in perm)
                words = []
                key = list(start)
                for n,j in enumerate(inds,1):
                    # Sort parallel edges the same way at both ends.
                    links = [(rr.index(a)-len(rr) if a in rr else sum(adj[a])-n,a)
                             for a in gs[j]]
                    h *= sign(links)
                    row = sorted(links)
                    key.extend(k for k,a in row)
                    words.append(''.join(a for k,a in row))
                key = tuple(key)
                if best is None or key < best:
                    best = key
                    value = normalize(rr+''.join(words))
                    parity = h
                elif key == best and parity != h:
                    parity = 0
    return value, parity


def relations(name):
    target = Counter()
    for c,rs,gs in terms(name):
        v,h = canonical(rs,gs)
        if h:
            target[v] += c*h
    nr = len(rs)
    queue = list(target)
    seen = set(queue)
    rows = {}

    def add(items,kind):
        weights = Counter()
        for rs,gs in items:
            v,h = canonical(rs,gs)
            if h:
                if v not in seen:
                    queue.append(v)
                    seen.add(v)
                weights[v] += h
        row = tuple(sorted((k,v) for k,v in weights.items() if v))
        if row:
            rows.setdefault(row,(kind,items))

    for line in queue:
        fields = tuple(line[i:i+4] for i in range(0,len(line),4))
        gs = fields[nr:]
        for l,r in enumerate(fields[:nr]):
            rest = fields[:l]+fields[l+1:nr]
            a,b,c,d = r
            add([((w,)+rest,gs) for w in (r,a+c+d+b,a+d+b+c)],'cyclic')
            for (a,b,c,d),_ in orientations(r):
                # R_abcd G_dijk is one summand of ([nabla_a,nabla_b]G)_cijk.
                j = next((k for k,g in enumerate(gs) if d in g),None)
                if j is None:
                    continue
                free = gs[j].replace(d,c)
                items = []
                for i,f in enumerate(free):
                    word = free[:i]+d+free[i+1:]
                    items.append(((a+b+f+d,)+rest,gs[:j]+(word,)+gs[j+1:]))
                add(items,'comm')
    return queue,rows,target


def matrix(keys,rows):
    cols = {k:i for i,k in enumerate(keys)}
    return SparseMatrix(len(keys),len(rows),{(cols[k],i):v
                        for i,row in enumerate(rows) for k,v in row})


def solve(mat):
    result,piv = DomainMatrix.from_Matrix(mat,fmt='sparse').rref(method='GJ')
    return result.to_Matrix()[:len(piv),-1],piv
