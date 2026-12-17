"""Test the entire span of bilinear insertions in the two quartic invariants."""
from shift import *
from itertools import combinations_with_replacement


def twice():
    directions=[tuple(Q(int(i==j)) for i in range(4)) for j in range(4)]
    for name in ('t8t8R4','E'):
        for i,j in combinations_with_replacement(range(4),2):
            yield variation(variation(initial([name]),directions[i]),directions[j])


def reduced(keys,rows,vectors):
    # Keep only degree R^2 and above. Ricci terms from R^3 must flow into R^2.
    ks=[k for k in keys if nR(k)>=2]
    index=set(ks)
    order=sorted(rows,key=lambda r:(max(nR(t[0]) for t in r),
                               {'cyc':0,'P':1,'U':2,'W':3}[rows[r][0]],len(r)))
    cols=[[(k,v) for k,v in r if k in index] for r in order]
    reps=sorted(ks,key=choice)
    extra=[[(k,c) for k,c in v.items() if nR(k)>=2] for v in vectors]
    mat=sparse(ks,[*cols,*[((k,1),) for k in reps],*extra])
    rr,piv=DomainMatrix.from_Matrix(mat,fmt='sparse').rref(method='GJ')
    rr=SparseMatrix(*rr.shape,rr.to_dok())
    keep=[i for i,j in enumerate(piv) if j>=len(cols)]
    print(Counter(nR(reps[piv[i]-len(cols)]) for i in keep))
    return [reps[piv[i]-len(cols)] for i in keep],rr[keep,-len(extra):]
