"""Test if derivative of curvature can be avoided in the cubic reduction."""
from shift import *


def cubic_keys(ks):
    return [k for k in ks if nR(k)==3 and all(len(set(f[2:]))==4 for f in k)]


def cubic_problem(keys,td):
    rk=cubic_keys(keys)
    basis=set(rk)
    cols={}
    for k in rk:
        for tag,item in generate(k):
            if tag=='cyc':
                terms=collect(item)
            elif tag=='U':
                op,h=canon(item)
                if not h:continue
                terms=collect(unpack(Q(1),op))
                for f,v in collect(integrate(Q(1),op)).items():
                    if 'L' in kind(f):terms[f]-=v
            else:continue
            col=tuple(sorted((f,v) for f,v in terms.items() if v and (f in basis or 'L' in kind(f))))
            if col:cols[col]=tag
    lk=list(dict.fromkeys(k for col in cols for k,v in col if 'L' in kind(k)))
    seen=set(lk)
    for k in lk:
        for row in bianchi(k):
            if row:
                cols[tuple(sorted(row.items()))]='B'
                for f in row:
                    if f not in seen:
                        seen.add(f)
                        lk.append(f)
    print('coupled',len(rk),len(lk),len(cols),flush=True)
    # Contracted differential Bianchi terms can be removed with derivative of Ricci.
    ign=[k for k in lk if any(f[0]=='L' and len(set(f[3:]))<4 for f in k)]
    order=sorted(cols,key=lambda t:(cols[t]=='U',len(t)))
    reps=ign+lk+rk
    vectors=[td]+[variation(gravity(),tuple(Q(int(j==i)) for j in range(4))) for i in range(4)]
    m=sparse(rk+lk,[*order,*[((k,1),) for k in reps],*[
        [(k,v) for k,v in d.items() if k in basis] for d in vectors]])
    rr,piv=DomainMatrix.from_Matrix(m,fmt='sparse').rref(method='GJ')
    rr=SparseMatrix(*rr.shape,rr.to_dok())
    chosen=[i for i,j in enumerate(piv) if j>=len(order)+len(ign)]
    X=rr[chosen,-5:]
    return X
