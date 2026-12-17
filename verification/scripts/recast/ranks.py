"""Diagnostics on the images of the proposed curvature shifts."""
from hessian import *
from obstruction import cubic_problem


def rank(M):
    return len(DomainMatrix.from_Matrix(M,fmt='sparse').rref(method='GJ')[1])


def diagnose(keys,rows,target,p):
    directions=[variation(gravity(),tuple(Q(i==j) for i in range(4))) for j in range(4)]
    vectors=[initial(['G2R3']),*directions,*twice(),target]
    reps,X=reduced(keys,rows,vectors)
    cubic=[i for i,f in enumerate(reps) if nR(f)==3]
    quad=[i for i,f in enumerate(reps) if nR(f)==2]
    m=X[cubic,1:5]
    expected=X[cubic,0]
    assert len(cubic)==7 and rank(m)==4
    assert m*SparseMatrix(list(SHIFT))==expected and not any(X[cubic,-1])
    assert m*SparseMatrix([-SHIFT[0],*SHIFT[1:]])!=expected
    print('PASS cubic shift, rank 4, wrong H sign rejected')
    base=X[quad,5:-1]
    res=X[quad,-1]
    assert len(quad)==14 and rank(base)==12 and rank(base.row_join(res))==13
    miss={reps[quad[i]]:res[i] for i in range(len(quad)) if not any(base[i,:])}
    assert set(miss.values())=={56,20} and len(miss)==2
    assert all(matching(f)==(1,2) for f in miss)
    assert all(p[reps[j]]==X[j,-1] for j in quad)
    print('PASS double insertion ranks 12/13, missing H N terms',miss)
    full=cubic_problem(keys,initial(['G2R3']))
    assert rank(full)==5 and rank(full[:,1:])==4
    print('PASS retaining gradient of curvature increases augmented rank to 5')
    count=Counter(nR(k) for k in p)
    assert count=={0:59,1:1,2:14}
    print('PASS algebraic counts',count)
