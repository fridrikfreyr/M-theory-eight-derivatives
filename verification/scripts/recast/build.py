"""Construct the complete representative. No writes outside runs/R1/recast."""
from hessian import *
import time, resource

OUT = action_input().run_dir('R1')/'recast'   # disposable output (the tables that check.py and remainder.py read)
ALG = ['G2R3','g240','g160','g080']
DER = {'B32':16,'B33':Q(8,3),'Lodd':1,'g142':1,'g231':1,'g053':1,
       'g062':1,'g151':1,'g071':1}
CS = {'C_trR4':-4,'C_trR2sq':1}


def weighted(weights):
    return collect((v*w,k) for name,w in weights.items() for v,k in read(name))


def fold_source(v,k):
    # An alternating symbol already holding both four-forms gives the
    # leading source directly. Keep the form-equation residual as well.
    eps=next((f[2:] for f in k if f[0]=='E'),None)
    if eps and not any(f[0]=='F' for f in k):
        full=[f for f in k if f[0]=='G' and set(f[2:])<=set(eps)]
        if len(full)>=2:
            a,b=full[:2]
            right=a[2:]+b[2:]
            left=''.join(i for i in eps if i not in right)
            h=parity([eps.index(i) for i in left+right])
            rest=tuple(f for f in k if f[0]!='E' and f not in (a,b))
            z=fresh(k,1)
            yield 1152*h*v,rest+('D:'+z+z+left,)
            yield -1152*h*v,rest+('F:'+left,)
            return
    yield v,k


def solve_action():
    original=initial(ALG)
    grav=gravity()
    shifted=shift(grav)
    target=Counter(original)
    target.update(grav)
    target.subtract(shifted)
    target=Counter({k:v for k,v in target.items() if v})
    keys,rows=closure(dict.fromkeys(list(original)+list(target)))
    extend(keys,rows)
    keys,more=closure(keys)
    rows.update(more)
    print('columns',len(keys),len(rows),flush=True)
    p,e=reduce_order(keys,rows,target,sorted(keys,key=choice))
    return keys,rows,target,p,e


def bulk(e):
    d=weighted(DER)
    d.update(collect(descend(e)))
    return collect((w,f) for k,v in d.items() for w,f in fold_source(v,k))


def write(name,d):
    file=OUT/(name+'.txt')
    with open(file,'w') as stream:
        for sig,part in sorted(split(d).items()):
            stream.write(f'# {sig} ({len(part)})\n')
            stream.write(printed(part))


def paired(fs):
    gs=[f[2:] for f in fs if f[0]=='G']
    def choices(inds):
        if not inds:
            yield (),(),1
            return
        a=gs[inds[0]]
        for i in range(1,len(inds)):
            b=gs[inds[i]]
            z=''.join(sorted(set(a)&set(b)))
            if not z:continue
            x,y=[''.join(c for c in t if c not in z) for t in (a,b)]
            h=parity(a)*parity(x+z)*parity(b)*parity(y+z)
            block=('S' if len(z)==4 else {1:'N',2:'H',3:'M'}[len(z)]+':'+x+y)
            for score,words,g in choices(inds[1:i]+inds[i+1:]):
                yield tuple(sorted((len(z),)+score)),(block,)+words,h*g
    _,f,h=max(choices(tuple(range(len(gs)))))
    return tuple(t for t in fs if t[0]=='R')+f,h


def block_table(p):
    out=Counter()
    for k,c in p.items():
        f,h=paired(k)
        out[f]+=c*h
    return out


def export(p,e):
    OUT.mkdir(exist_ok=True)
    report(p)
    write('algebraic',p)
    write('bilinears',block_table(p))
    write('transfer',e)
    write('chern_simons',weighted(CS))
    d=bulk(e)
    # Apply dG=0 and both curvature Bianchi identities to the five
    # large even sectors where commutators introduced new terms.
    short=Counter()
    for sig,group in split(d).items():
        if sig in ('DDGGGG','DDGGR','DDRR','DGGGL','DGLR'):
            group=hooks(group)
        short.update(group)
    d=short
    report(d)
    for name,test in [('boundary',lambda k:'V' in k),
                      ('equations',lambda k:'F' in k or 'P' in k),
                      ('derivative',lambda k:not set('VFP')&set(k))]:
        write(name,Counter({k:v for k,v in d.items() if test(kind(k))}))


if __name__=='__main__':
    t=time.monotonic()
    keys,rows,target,p,e=solve_action()
    from ranks import diagnose
    diagnose(keys,rows,target,p)
    export(p,e)
    print('seconds',time.monotonic()-t,'peak RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
