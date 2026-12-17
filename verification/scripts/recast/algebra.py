"""Generate relations with their complete right hand sides, including traces."""
from tensor import *
from sympy import SparseMatrix
from sympy.polys.matrices import DomainMatrix


def unpack(c,fs):
    """Expand a U or a P residual in the algebraic basis."""
    for j,f in enumerate(fs):
        t,word = f.split(':')
        rest = fs[:j]+fs[j+1:]
        if t=='U':
            a,b = word[:2]
            v = word[2:]
            z = fresh(fs,1)
            for i,k in enumerate(v):
                yield c,rest+('R:'+a+b+k+z,'G:'+v[:i]+z+v[i+1:])
            return
        if t=='P':
            a,b = word
            z = fresh(fs,4)
            yield c,rest+('R:'+z[0]+a+z[0]+b,)
            yield -c/12,rest+('G:'+a+z[:3],'G:'+b+z[:3])
            yield c*(11 if a==b else 1)/144, tuple(r.replace(b,a) for r in rest)+('G:'+z,)*2
            return
    yield c,fs


def orientations(r):
    for x,y in ((r[:2],r[2:]),(r[2:],r[:2])):
        for i,j in product((1,-1),repeat=2):
            yield x[::i]+y[::j],i*j


def generate(fs):
    """Cyclic, Ricci and curvature-on-flux relations."""
    for i,f in enumerate(fs):
        if f[0]!='R':
            continue
        r = f[2:]
        rest = fs[:i]+fs[i+1:]
        a,b,c,d = r
        if len(set(r))<4:
            x = next(u for u,h in orientations(r) if u[0]==u[2])
            yield 'P',rest+('P:'+x[1]+x[3],)
            continue
        yield 'cyc',[(1,rest+('R:'+w,)) for w in (r,a+c+d+b,a+d+b+c)]
        for (a,b,c,d),h in orientations(r):
            for j,g in enumerate(rest):
                if g[0]=='G' and d in g[2:]:
                    yield 'U',rest[:j]+rest[j+1:]+('U:'+a+b+g[2:].replace(d,c),)


def closure(initial):
    keys = list(initial)
    seen = set(keys)
    rows = {}
    done = set()
    for k in keys:
        for kind,items in generate(k):
            if kind=='cyc':
                v = collect(items)
                op = ()
            else:
                op,h = canon(items)
                if not h or op in done:
                    continue
                done.add(op)
                v = collect(unpack(Q(1),op))
            if not v:
                continue
            sig = tuple(sorted(v.items()))
            rows.setdefault(sig,(kind,op))
            for f in v:
                if f not in seen:
                    keys.append(f)
                    seen.add(f)
    return keys,rows


def sparse(keys,cols):
    index = {k:i for i,k in enumerate(keys)}
    return SparseMatrix(len(keys),len(cols),{(index[k],j):v for j,col in enumerate(cols)
                                               for k,v in col if v})


def solve(mat):
    m,piv = DomainMatrix.from_Matrix(mat,fmt='sparse').rref(method='GJ')
    assert mat.cols-1 not in piv
    x = SparseMatrix(*m.shape,m.to_dok())[:len(piv),-1]
    assert mat[:,list(piv)]*x==mat[:,-1]
    return {j:Q(x[i]) for i,j in enumerate(piv) if x[i]},piv


def nR(fs):
    return sum(t[0]=='R' for t in fs)


def preference(fs):
    gs = [set(f[2:]) for f in fs if f[0]=='G']
    rs = [f[2:] for f in fs if f[0]=='R']
    links = sorted([-len(a&b) for a,b in combinations(gs,2)])
    return (nR(fs),any(len(set(r))<4 for r in rs),
            -sum(len(set(x)&set(y)) for x,y in combinations(rs,2)),links,fs)


def initial(names):
    return collect((v,fs) for n in names for v,fs in read(n))
