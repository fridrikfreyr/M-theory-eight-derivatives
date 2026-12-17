"""Polarize J=t8t8+E/4 as a polynomial on symmetric bivector operators."""
from prefer import *

SHIFT = (Q(-1,6),Q(-1,24),Q(1,24),Q(-1,288))


def insert(fields,j,weights):
    a,b,c,d = fields[j][2:]
    left = fields[:j]+fields[j+1:]
    x = fresh(fields,4)
    h,k,l,m = weights
    for coeff,first,second in [(h,a+b,c+d),(k,a+c,b+d),(-k,a+d,b+c)]:
        if coeff:
            yield coeff,left+('G:'+first+x[:2],'G:'+second+x[:2])
    # g wedge M and the unit sectional tensor times G^2.
    for f,sgn in orientations(a+b+c+d):
        u,v,w,z = f
        if l:
            extra = ('G:'+v+x[:3],'G:'+z+x[:3])
            fac = 11 if u==w else 1
            yield sgn*fac*l/2,tuple(t.replace(w,u) for t in left+extra)
        if m:
            fac = 11 if u==w else 1
            v,z = v.replace(w,u),z.replace(w,u)
            if v==z:
                fac *= 11
            yield sgn*fac*m/4,tuple(t.replace(w,u).replace(z,v) for t in left)+('G:'+x,)*2


def variation(d,weights):
    return collect((v*c,ff) for fs,c in d.items() for j,f in enumerate(fs)
                   if f[0]=='R' for v,ff in insert(fs,j,weights))


def gravity():
    return collect((c*w,f) for n,w in [('t8t8R4',1),('E',Q(1,4))] for c,f in read(n))


def shift(poly,weights=SHIFT):
    out = Counter(poly)
    for n in range(1,5):
        poly = variation(poly,weights)
        for k in poly:
            poly[k] /= n
        out.update(poly)
    return Counter({k:v for k,v in out.items() if v})
