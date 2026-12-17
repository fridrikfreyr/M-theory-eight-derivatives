"""Three Einstein surfaces and a five-dimensional Einstein factor."""
from itertools import product
from functools import lru_cache
from collections import Counter
from reduce_flux import Q, terms

# Each surface carries its own two-dimensional alternating symbol.
# Pair a four-form into two such symbols on different surfaces.
pairs = ((0,1,2,3),(0,2,1,3),(0,3,1,2))
def networks(rs,gs):
    edges = []
    for r in rs:
        edges.extend((r[:2],r[2:]))
    for choice in product(range(3),repeat=len(gs)):
        arcs=edges.copy()
        for g,i in zip(gs,choice):
            a,b,c,d=pairs[i]
            arcs.extend((g[a]+g[b],g[c]+g[d]))
        adj={}
        for n,(a,b) in enumerate(arcs):
            adj.setdefault(a,[]).append(2*n)
            adj.setdefault(b,[]).append(2*n+1)
        link=[0]*(2*len(arcs))
        for a,b in adj.values():
            link[a]=b
            link[b]=a
        loop=[-1]*len(arcs)
        count=0
        w=(-1)**choice.count(1)
        for n in range(len(arcs)):
            if loop[n]>=0: continue
            j=2*n
            size=0
            while loop[j//2]<0:
                loop[j//2]=count
                size+=1
                if j%2: w=-w
                j=link[j^1]
            if size%2: break
            w*=2*(-1)**(size//2)
            count+=1
        else:
            if all((a!=b or j<len(rs)) for j,(a,b) in enumerate(zip(loop[::2],loop[1::2]))):
                yield tuple(loop),w

@lru_cache(10000)
def colour(loops,nr):
    out=Counter()
    for labels in product(range(3),repeat=1+max(loops,default=-1)):
        cols=[labels[i] for i in loops]
        g=cols[2*nr:]
        if any(i!=j for i,j in zip(cols[:2*nr:2],cols[1:2*nr:2])): continue
        if any(i==j for i,j in zip(g[::2],g[1::2])): continue
        flux=[3-i-j for i,j in zip(g[::2],g[1::2])]
        out[tuple(sorted(cols[:2*nr:2])),tuple(sorted(flux))]+=1
    return out

def blocks(rs,gs):
    rest=list(rs)
    seen=set(''.join(gs))
    for _ in rs:
        for r in rest.copy():
            if seen.intersection(r):
                seen.update(r)
                rest.remove(r)
    return tuple(r for r in rs if r not in rest),tuple(rest)

def generate(name):
    out=Counter()
    for c,rs,gs in terms(name):
        group,rest=blocks(rs,gs)
        for loops,w in collect_loops(networks(group,gs)).items():
            if w:
                for (k,f),v in colour(loops,len(group)).items():
                    out[k,f,rest]+=c*w*v
    return out

def collect_loops(values):
    result=Counter()
    for k,c in values: result[k]+=c
    return result


def evaluate(data, X, B):
    """X are the three squared fluxes. B is a diagonal Weyl tensor."""
    from product_curvature import graphs, pieces, hom
    from math import prod
    q = sum(X)
    K = [Q(q,3)-Q(x,2) for x in X]

    @lru_cache(None)
    def component(word):
        z = hom(word,B,-Q(q,24))
        two = hom(word,[{1:1},{0:1}],1)[0]
        z[0] += two*sum(k**(len(word)//2) for k in K)
        return z

    @lru_cache(None)
    def pure(rs):
        out = Counter()
        for edges,w in graphs(rs):
            poly = {0:w}
            for word in pieces(edges):
                a = Counter()
                for i,v in poly.items():
                    for j,t in enumerate(component(word)):
                        a[i+j] += v*t
                poly = a
            out.update(poly)
        return out

    result = Counter()
    for (k,f,r),c in data.items():
        if not c:
            continue
        assert f[::2]==f[1::2]
        y = c*prod(K[i] for i in k)*prod(X[i] for i in f[::2])
        for i,v in pure(r).items():
            result[i] += v*y
    return result
