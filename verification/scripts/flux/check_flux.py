"""Exact flux identities. Run from the verification directory with Python >=3.9."""
import resource
import sys
import time
from math import prod
from reduce_flux import Q, Counter, raw, reduced, ACTION, action_input
from product_curvature import sample, diagonal
from surfaces import generate, evaluate
from jet import jets
from verify import compare

WEIGHTS = [('t8t8R4',1),('E',Q(1,4)),('G2R3',1),('g240',1),('g160',1),('g080',1)]
results = []


def check(name, residual, control):
    ok = residual == 0 and control != 0
    results.append(ok)
    print('PASS' if ok else 'FAIL', name,'residual',residual,'control',control,flush=True)


def error(a,b):
    return max(abs(a.get(k,0)-b.get(k,0)) for k in set(a)|set(b))


def plane():
    c = 10927873
    r = reduced(raw('g160'))
    g = raw('g080')
    check('simple G6R and G8',max(error(r,{'ABAB':-c}),
          error(g,{():Q(4721614561,324)})),error(r,{'ABAB':c}))
    t = Counter(reduced(raw('g240')))
    for x,y in [('ABCDACBD','ABCDABCD'),('ABCdACBd','ABCdABCd'),('AbcdAcbd','AbcdAbcd')]:
        t[y] += t.pop(x)/2
    z = t.pop('AbCdAdCb')
    t['AbCdAbCd'] += z
    t['ABcdABcd'] -= z/2
    expected = dict(ABABCDCD=968,ABACBDCD=-8608,ABAcBDDc=4928,AbAcDbDc=4576,
                    ABCDABCD=1864,ABCdABCd=3040,ABcdABcd=496,AbCdAbCd=-4384,
                    AbcdAbcd=-992,abcdabcd=62)
    check('projected G4R2',error(t,expected),z/2)
    d = jets('g062')
    coeff = {('AA','ABcABc'):14612,('BB','abCabC'):2996,('uu','AA'):71108,('uu','aa'):44996}
    for k in d:
        d[k] = 3*(d[k]-c*(5 if k[0]=='uu' else 1))
    check('moving plane',max(error(d,coeff),abs(324*(g[()]-Q(4*c,3))-773425)),3*c)
    # Warped product e^(2v) dx_4^2 + dy_7^2 with coordinate volume flux.
    # Values per q^3. v' and v'' taken along one transverse direction.
    for p,h in [(2,3),(-1,7)]:
        u = -4*p
        div = -4*h+(4*p+6*u)*u
        rhs = 4*p*p+5*u*u-4*(h+p*p)
        check('weighted divergence',abs(div-rhs),abs(div-rhs+u*u))
    caps = []
    action_input().require_action()
    for name in ('g071','g151','g053','g231','Lodd'):
        for line in (ACTION/(name+'.txt')).read_text().splitlines():
            if line.startswith('#') or not line:
                continue
            _,eps,*fields = line.split()
            # Every D supplies at most one transverse index after antisymmetrization.
            cap = sum(min(len(set(eps[2:]) & set(f[2:])),{'D':1,'R':2,'G':0}[f[0]])
                      for f in fields)
            # Relax the closed/simple condition on D in the control.
            unrestricted = sum(min(len(set(eps[2:]) & set(f[2:])),
                               {'D':4,'R':2,'G':0}[f[0]]) for f in fields)
            caps.append((cap,unrestricted))
    check('odd densities on closed simple flux',sum(i>=7 for i,j in caps),
          sum(j>=7 for i,j in caps))


def weyl(B):
    # Quadratic norm and both possible cubic contractions.
    function = diagonal(B,[],0,0)
    def value(*args):
        return function({args:1}).get((len(args),0),0)
    return (value('ABCD','ABCD'),value('ABCD','ABEF','CDEF'),
            value('ABCD','AECF','BEDF'),function(raw('t8t8R4')).get((4,0),0))


def products():
    data = [(raw(n),w,i-1 if i else 0) for i,(n,w) in enumerate(WEIGHTS)]
    pairs = []
    for seed,s in [(0,1),(1,-2),(7,3)]:
        A,B = sample(4,4),sample(7,seed)
        a,ia,ja,ta = weyl(A)
        b,i,j,tb = weyl(B)
        pairs.append((i,j))
        assert ia and ia==2*ja
        ev = diagonal(A,B,4*s,-s)
        out = Counter()
        for terms,w,n in data:
            for key,v in ev(terms).items():
                out[key] += w*(36*s)**n*v
        want = {(4,0):ta,(0,4):tb,(2,2):48*a*b,(0,3):1152*s*(4*i-8*j),
                (0,2):-13824*s*s*b,(2,0):55296*s*s*a,(0,0):7962624*s**4}
        check('Einstein product s='+str(s),error(out,want),want[0,3])
    assert pairs[0][0]*pairs[1][1]!=pairs[1][0]*pairs[0][1]


def overlap(B):
    # For X=(72,0,0) we have s=2. Two surfaces of curvature 24 make
    # the four-fold, the other surface of curvature -12 joins the five-fold.
    A = [{j:(24 if i//2==j//2 else 0)-8 for j in range(4) if i!=j}
         for i in range(4)]
    D = [{j:2+(-12 if i<2 and j<2 else B[i-2][j-2]-3 if min(i,j)>=2 else 0)
          for j in range(7) if i!=j} for i in range(7)]
    assert all(sum(row.values())==0 for row in A+D)
    a,_,_,ta = weyl(A)
    b,i,j,tb = weyl(D)
    w,_,_,tw = weyl(B)
    cubic = 4*i-8*j
    fr = ta+tb+48*a*b+2304*(cubic+24*(4*a-b)+6912*8)
    three = tw+4*72**2*w+1423*72**4//36
    check('single flux overlap',abs(fr-three),abs(fr-three-2304*cubic))


def surfaces():
    total = Counter()
    for name,w in WEIGHTS:
        for k,v in generate(name).items():
            total[k] += w*v
    for seed,X in enumerate([(1,0,0),(1,1,0),(1,2,0),(1,1,1),(1,4,9),(9,4,1),(25,9,4)]):
        B = sample(5,seed+2)
        q = sum(X)
        p = (q*q-sum(x*x for x in X))//2
        b,i,j,t = weyl(B)
        assert i==2*j
        out = evaluate(total,X,B)
        const = Q(1423,36)*q**4-Q(499,3)*q*q*p+108*p*p+180*q*prod(X)
        want = {0:const,2:(4*q*q+72*p)*b,4:t}
        check('three surfaces '+str(X),error(out,want),q**4)


if __name__=='__main__':
    start = time.monotonic()
    for name in ('g160','g240'):
        check(name+' symmetric squares',*compare(name))
    plane()
    products()
    surfaces()
    overlap(sample(5,8))
    print(f'{sum(results)}/{len(results)} checks passed in {time.monotonic()-start:.2f} s')
    print('peak RSS (bytes on macOS, KiB on Linux)',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    sys.exit(not all(results))
