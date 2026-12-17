"""Translate the three remainders and test the span of all metric quartics."""
from check import (Q, ABC, Counter, SparseMatrix, DomainMatrix, canon, choice,
                   closure, collect, nR, shift, SHIFT, variation, restore,
                   ztest, norm, subtract, table, solve, sparse, solve_action,
                   block_table, report, write, OUT, read, unpair)
import resource
import time


def pair_slots(slots):
    if not slots:
        yield ()
        return
    for j in range(1,len(slots)):
        for tail in pair_slots(slots[1:j]+slots[j+1:]):
            yield ('R:'+slots[0]+slots[j],)+tail


def quartics():
    # A contraction graph on eight antisymmetric pairs is 2-regular.
    # Self-loops vanish. Enumerate its cycle lengths, then match the
    # vertices into four copies of the symmetric bivector operator.
    for lengths in [(8,),(6,2),(5,3),(4,4),(4,2,2),(3,3,2),(2,2,2,2)]:
        slots = []
        for n in lengths:
            word = ABC[len(slots):len(slots)+n]
            slots.extend(a+b for a,b in zip(word,word[1:]+word[0]))
        for fields in pair_slots(slots):
            f,h = canon(fields)
            if h:
                yield f


def order_key(rows,relation):
    return (max(nR(f) for f,v in relation),
            {'cyc':0,'P':1,'U':2,'W':3}[rows[relation][0]],len(relation))


def shifted_basis(keys,rows,p):
    reps = sorted(p,key=choice)
    cols = [shift({f:Q(1)}) for f in reps]
    order = sorted(rows,key=lambda r:order_key(rows,r))
    mat = sparse(keys,[*order,*[d.items() for d in cols],p.items()])
    x,piv = solve(mat)
    assert set(range(len(order),len(order)+len(reps))) <= set(piv)
    new = Counter({reps[j-len(order)]:v for j,v in x.items() if j>=len(order)})
    extra = Counter({rows[order[j]][1]:v for j,v in x.items()
                     if j<len(order) and rows[order[j]][0]!='cyc'})
    return new,extra


def linear_source(keys,rows,p):
    # Project the first variation of each quadratic row separately.
    ks = [k for k in keys if nR(k)==1]
    rel = [[(f,v) for f,v in r if nR(f)==1] for r in rows
           if max(nR(f) for f,v in r)==1]
    linear, = [f for f in p if nR(f)==1]
    quad = [f for f in p if nR(f)==2]
    vs = [variation({f:p[f]},SHIFT) for f in quad]
    mat = sparse(ks,[*rel,[(linear,1)],*[v.items() for v in vs]])
    red,piv = DomainMatrix.from_Matrix(mat,fmt='sparse').rref(method='GJ')
    assert piv[-1]==len(rel)
    last = red.rep[len(piv)-1]
    sources = [(p[f],last[len(rel)+1+i]) for i,f in enumerate(quad)
               if last.get(len(rel)+1+i,0)]
    assert sources==[(-48,20)]
    print('PASS linear projection, sole source and contribution',sources)


def rank(m):
    return len(DomainMatrix.from_Matrix(m,fmt='sparse').rref(method='GJ')[1])


def pure_test(keys,rows,p):
    basis = sorted(set(quartics()))
    assert len(basis)==57
    columns = [shift({k:Q(1)}) for k in basis]
    ks,rs = closure(dict.fromkeys(keys+basis+[f for d in columns for f in d]))
    rs.update(rows)
    assert set(ks)-set(keys)==set(basis)
    coords = sorted(ks,key=choice)
    mat = sparse(ks,[*sorted(rs,key=len),*[((f,1),) for f in coords],
                     *[d.items() for d in columns],p.items()])
    red,piv = DomainMatrix.from_Matrix(mat,fmt='sparse').rref(method='GJ')
    indices = [i for i,j in enumerate(piv) if j>=len(rs)]
    reps = [coords[piv[i]-len(rs)] for i in indices]
    X = SparseMatrix(*red.shape,red.to_dok())[indices,-len(columns)-1:]
    ranks = []
    for degree in range(4,-1,-1):
        take = [i for i,f in enumerate(reps) if nR(f)>=degree]
        ranks.append((rank(X[take,:-1]),rank(X[take,:])))
    assert ranks==[(7,7),(13,13),(24,25),(24,25),(54,55)]
    missing = {f:X[i,-1] for i,f in enumerate(reps)
               if nR(f)==2 and not any(X[i,:-1]) and X[i,-1]}
    assert sorted(missing.values())==[20,56]
    assert all(p[f]==v for f,v in missing.items())
    print('PASS quartic ranks through successive orders',ranks)


def counts(d):
    return [sum(nR(f)==n for f in d) for n in (2,1,0)]


def run():
    p = table('algebraic')
    direct = shift(p,tuple(-v for v in SHIFT))
    assert counts(direct)==[14,70,80] and not norm(subtract(shift(direct),p))
    assert norm(subtract(shift(p),p))
    print('PASS direct substitution and inverse',counts(direct),flush=True)
    keys,rows,_,old,_ = solve_action()
    assert p==old
    new,extra = shifted_basis(keys,rows,p)
    assert counts(new)==[14,1,59]
    assert all(new[f]==p[f] for f in p if nR(f)==2)
    linear, = [f for f in p if nR(f)==1]
    assert p[linear]==Q(436,45) and new[linear]==Q(-464,45)
    linear_source(keys,rows,p)
    pure_test(keys,rows,p)
    report(new)
    report(extra)
    # X stands for the shifted curvature. The additional transfer uses
    # ordinary P, U and W with the signs of the original certificate.
    blocks = {tuple('X:'+f[2:] if f[0]=='R' else f for f in fs):v
              for fs,v in block_table(new).items()}
    write('shifted_bilinears',blocks)
    write('shifted_extra',extra)
    restored = [(v,tuple('R:'+f[2:] if f[0]=='X' else f for f in fs))
                for v,fs in read('shifted_bilinears',OUT)]
    back = shift(collect(unpair(restored)))
    back.update(collect((c,k) for v,fs in read('shifted_extra',OUT)
                        for c,k in restore(v,fs)))
    back.subtract(p)
    assert not norm(ztest(back))
    back[linear] += 1
    control = norm(ztest(back))
    assert control
    print('PASS shifted remainder plus transfer, residual 0, control',control)


if __name__=='__main__':
    start = time.monotonic()
    run()
    print('seconds',time.monotonic()-start,'peak RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
