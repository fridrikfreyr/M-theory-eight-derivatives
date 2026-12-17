"""Find representatives made from quadratic flux tensors."""
from flow import *

def matching(fs):
    gs=[set(f[2:]) for f in fs if f[0]=='G']
    def rec(todo):
        if not todo:
            yield ()
        else:
            for i in range(1,len(todo)):
                link=len(gs[todo[0]]&gs[todo[i]])
                for tail in rec(todo[1:i]+todo[i+1:]):
                    yield tuple(sorted((link,)+tail))
    return max(rec(list(range(len(gs)))))


def choice(k):
    m=matching(k)
    return (nR(k),tuple(m.count(i) for i in range(3)),preference(k))


def reduce_order(keys,rows,target,reps):
    order=sorted(rows,key=lambda r:(max(nR(t[0]) for t in r),
                               {'cyc':0,'P':1,'U':2,'W':3}[rows[r][0]],len(r)))
    mat=sparse(keys,[*order,*[((k,1),) for k in reps],target.items()])
    x,piv=solve(mat)
    p=Counter({reps[j-len(order)]:v for j,v in x.items() if j>=len(order)})
    e=Counter({rows[order[j]][1]:v for j,v in x.items() if j<len(order) and rows[order[j]][0]!='cyc'})
    return p,e
