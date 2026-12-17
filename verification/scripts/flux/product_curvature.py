"""Diagonal curvature operator on each factor. Exact coefficient extraction."""
from functools import cache
from itertools import product
from reduce_flux import Counter, normalize


def graphs(rs):
    letters=''.join(rs)
    for flips in product((0,1), repeat=len(rs)):
        word=letters
        for i,f in enumerate(flips):
            for j in (0,1):
                x,y=word[4*i+j],word[4*i+2+(j^f)]
                z=x.upper() if y.isupper() else x
                word=word.replace(x,z).replace(y,z)
        edges=tuple(word[i:i+2] for i in range(0,len(word),4))
        if all(a!=b for a,b in edges):
            yield edges,(-1)**sum(flips)


def pieces(edges):
    todo=list(edges)
    while todo:
        part=[todo.pop()]
        for e in part:
            for f in todo.copy():
                if set(e)&set(f):
                    todo.remove(f)
                    part.append(f)
        yield ''.join(part)


def hom(word,W,k):
    """Polynomial in the coefficient of W for k I + W."""
    labels=sorted(set(word))
    edges=[(labels.index(a),labels.index(b)) for a,b in zip(word[::2],word[1::2])]
    out=[0]*(len(edges)+1)
    for v in product(range(len(W)), repeat=len(labels)):
        if any(v[i]==v[j] for i,j in edges):
            continue
        coeff=[1]
        for i,j in edges:
            w=W[v[i]][v[j]]
            coeff=[a*k+b*w for a,b in zip(coeff+[0],[0]+coeff)]
        for i,c in enumerate(coeff):
            out[i]+=c
    return out


def diagonal(A,B,k,l):
    @cache
    def one(word):
        p=Counter({(i,0):v for i,v in enumerate(hom(word,A,k))})
        if word.islower():
            for j,v in enumerate(hom(word,B,l)):
                p[0,j]+=v
        return p

    def evaluate(d):
        out=Counter()
        for rs,c in d.items():
            for edges,w in graphs(rs):
                poly={(0,0):w*c}
                for part in pieces(edges):
                    temp=Counter()
                    for (u,v),x in poly.items():
                        for (i,j),y in one(normalize(part)).items():
                            if x and y: temp[u+i,v+j]+=x*y
                    poly=temp
                out.update(poly)
        return {k:v for k,v in sorted(out.items()) if v}
    return evaluate


def sample(n,seed):
    from random import Random
    rng=Random(seed)
    w=[{} for _ in range(n)]
    for i in range(n-1):
        for j in range(i):
            v=(rng.randint(-3,3) if (i,j)!=(n-2,n-3)
               else -sum(sum(t.values()) for t in w)//2)
            w[i][j]=w[j][i]=v
    for i in range(n-1):
        w[i][n-1]=w[n-1][i]=-sum(w[i].values())
    assert all(sum(t.values())==0 for t in w)
    return w
