"""Two ways of squaring a symmetric double two-form and their projections."""
from tensor import Q


def square(t, factor):
    """Expand B (crossed), Q (ordinary), K (trace), Y (alternating), Z (scalar)."""
    op,_,s = factor.partition(':')
    def pair(w):
        a,b,c,d = w
        return t+':'+a+b+'uv', t+':'+c+d+'uv'
    if op=='B':
        a,b,c,d = s
        yield 1,(t+':'+a+'u'+b+'v',t+':'+c+'u'+d+'v')
    elif op=='Y':
        a,b,c,d = s
        for w in (s,a+c+d+b,a+d+b+c):
            yield Q(1,3),pair(w)
    elif op=='K':
        yield 1,pair(s[0]+'w'+s[1]+'w')
    elif op=='Z':
        yield 1,pair('wxwx')
    else:
        assert op=='Q'
        yield 1,pair(s)


def compact():
    # In each line the first factor is built from R. A second B, Q or Y
    # is built from H. Y_R is proportional to the first Pontryagin form.
    return [
        (-48,'B:degl','B:degl'),
        (Q(-98,3),'Q:efgh','Q:efgh'),
        (Q(-19,2),'Y:efgh','Y:efgh'),
        (Q(16,9),'Q:ehij','M:de','H:dhij'),
        (Q(5,12),'Q:ghij','S','H:ghij'),
        (20,'Y:ghij','G:egmn','H:mnep','G:phij'),
        (Q(74,3),'K:eg','H:cdef','H:cgdf'),
        (Q(-146,9),'K:gh','M:ai','H:aghi'),
        (-28,'K:ej','H:adfl','N:aefdjl'),
        (Q(-152,27),'K:ef','M:de','M:fd'),
        (Q(133,54),'K:ek','S','M:ek'),
        (Q(-2,3),'Z','H:abgl','H:agbl'),
        (Q(-2,3),'Z','M:de','M:de'),
        (Q(-17,54),'Z','S','S')]


def expand():
    for c,first,*rest in compact():
        for d,rs in square('R',first):
            if rest[0][0] in 'BQY':
                for e,hs in square('H',rest[0]):
                    yield c*d*e,rs+tuple(f.replace('u','q').replace('v','r') for f in hs)
            else:
                yield c*d,rs+tuple(rest)
