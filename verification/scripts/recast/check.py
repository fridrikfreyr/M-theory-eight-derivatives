"""Reverse the exported transformation, using exact rational polynomials."""
from build import *
import sys
checks=[]


def test(name,value,control):
    ok=value==0 and control!=0
    print('PASS' if ok else 'FAIL',name,'residual',value,'control',control,flush=True)
    checks.append(ok)


def norm(v):
    return max(map(abs,v.values()),default=0)


def table(name):
    return collect(read(name,OUT))


def remove(fs,t):
    item=next(f for f in fs if f[0]==t)
    return item[2:],tuple(f for f in fs if f!=item)


def unpair(rows):
    for c,fs in rows:
        free=iter(fresh(fs,16))
        terms=[]
        for f in fs:
            if f[0] in ('R','G'):
                terms.append(f)
                continue
            n={'S':4,'M':3,'H':2,'N':1}[f[0]]
            z=''.join(next(free) for _ in range(n))
            a=f[2:]
            terms.extend(('G:'+a[:4-n]+z,'G:'+a[4-n:]+z))
        yield c,tuple(terms)


def differentiate(fs):
    a,rest=remove(fs,'V')
    for i,f in enumerate(rest):
        op={'D':'T','G':'D','R':'L'}[f[0]]
        yield 1,rest[:i]+rest[i+1:]+(op+':'+a+f[2:],)


def reverse_form(c,fs):
    # F=div G - *W. For epsilon F the contraction of the two
    # alternating tensors is -3! times the identity on W.
    abc,rest=remove(fs,'F')
    z=fresh(fs,8)
    yield c,rest+('D:'+z[0]*2+abc,)
    if 'E' in kind(fs):
        eps,others=remove(rest,'E')
        assert set(abc)<=set(eps)
        a=''.join(i for i in eps if i not in abc)
        h=parity([eps.index(i) for i in a+abc])
        yield 6*c*h,others+('W:'+a,)
    else:
        yield -c/1152,rest+('E:'+abc+z,'G:'+z[:4],'G:'+z[4:])


def reverse_bulk():
    yield from read('derivative',OUT)
    for c,fs in read('equations',OUT):
        if 'F' in kind(fs):
            yield from reverse_form(c,fs)
        else:
            yield c,fs
    for c,fs in read('boundary',OUT):
        for v,t in differentiate(fs):
            yield v*c,t


def hessian_split(d):
    # T_ab = sym(T)_ab + U_ab/2. Test the symmetric coefficient independently.
    sym=Counter()
    anti=Counter()
    for fs,c in d.items():
        if 'T' not in kind(fs):
            anti[fs]+=c
            continue
        word,rest=remove(fs,'T')
        a,b=word[:2]
        k,h=canon(rest+('T:'+b+a+word[2:],))
        sym[fs]+=c
        sym[k]+=h*c
        k,h=canon(rest+('U:'+word,))
        anti[k]+=h*c/2
    return sym,anti


def restore(c,fs):
    if 'P' in kind(fs):
        ab,rest=remove(fs,'P')
        i,j=ab
        x=fresh(fs,4)
        yield c,rest+('R:'+i+x[0]+j+x[0],)
        yield -c/12,rest+('G:'+x[:3]+i,'G:'+x[:3]+j)
        yield (11 if i==j else 1)*c/144,tuple(f.replace(i,j) for f in rest)+('G:'+x,)*2
    elif 'U' in kind(fs):
        word,rest=remove(fs,'U')
        ab,u=word[:2],word[2:]
        x=fresh(fs,1)
        for j,i in enumerate(u):
            yield (-1)**j*c,rest+('R:'+i+x+ab,'G:'+x+u[:j]+u[j+1:])
    elif 'W' in kind(fs):
        w,rest=remove(fs,'W')
        for left in combinations(w,4):
            a=''.join(left)
            b=''.join(i for i in w if i not in a)
            s=parity([w.index(i) for i in a+b])
            yield c*s/2,rest+('G:'+a,'G:'+b)
    else:
        yield c,fs


def symmetric_squares(fs):
    # R_abcd=Z_ac,bd-Z_ad,bc for Z in Sym^2(Sym^2 V).
    # This enforces Bianchi without using the forward cyclic equations.
    choices=[]
    for f in fs:
        if f[0]=='R':
            a,b,c,d=f[2:]
            choices.append([(1,'Z:'+a+c+b+d),(-1,'Z:'+a+d+b+c)])
        else:
            choices.append([(1,f)])
    for sub in product(*choices):
        yield prod(i for i,f in sub),tuple(f for i,f in sub)


def ztest(d):
    return collect((h*c,f) for k,c in d.items() if c for h,f in symmetric_squares(k))


def projections():
    # Test against a symmetric tensor and an independent four-form.
    cases=[
        ('Ricci trace of shift',('R:abad','P:bd'),
         [(Q(1,6),('P:bd','G:bijk','G:dijk')),
          (Q(1,144),('P:bb','G:ijkl','G:ijkl'))]),
        ('four-form part of shift',('R:abcd','O:abcd'),
         [(Q(-1,12),('O:abcd','G:abij','G:cdij'))])]
    for label,probe,expected in cases:
        got=collect(insert(probe,0,SHIFT))
        wanted=collect(expected)
        test(label,norm(subtract(got,wanted)),norm(wanted))


def missing_channels(rows):
    # Two R²HN terms outside the tested second variations. Replace the
    # Riemann product by its symmetric trace or its alternating projection.
    x=('H:adfl','N:aefdjl')
    t=('G:egmn','H:mnep','G:phij')
    proposed=[(-28,('R:ehik','R:jhik')+x)]
    for w in ('ghij','gijh','gjhi'):
        proposed.append((Q(20,3),('R:'+w[:2]+'kl','R:'+w[2:]+'kl')+t))
    for i,channel in enumerate(('symmetric tensor','Pontryagin form')):
        old=collect(unpair([(v,k) for v,k in rows if 'HNRR'==kind(k)
                            and v==(56,-20)[i]]))
        new=collect(unpair(proposed[:1] if i==0 else proposed[1:]))
        test(channel,norm(ztest(subtract(old,new))),norm(ztest(old)))


def check_outputs():
    projections()
    raw=table('algebraic')
    rows=list(read('bilinears',OUT))
    missing_channels(rows)
    from squares import expand, square
    quad=collect(unpair([(v,k) for v,k in rows if nR(k)==2]))
    proposal=collect(unpair(expand()))
    test('curvature squares',norm(ztest(subtract(quad,proposal))),norm(ztest(quad)))
    linear=collect(unpair([(v,k) for v,k in rows if nR(k)==1]))
    proposal=collect(unpair([(Q(-436,45),('R:elgm','H:dlmn')+f)
                             for c,f in square('H','B:degn')]))
    test('one curvature',norm(subtract(linear,proposal)),norm(linear))
    blocks=collect(unpair(rows))
    blocks.subtract(raw)
    test('M,H,N,S expansion',norm(blocks),norm(raw))
    cs=table('chern_simons')
    cs.subtract(weighted(CS))
    test('C wedge X8',norm(cs),norm(weighted(CS)))
    total=collect(reverse_bulk())
    total.subtract(weighted(DER))
    sym,anti=hessian_split(total)
    trans=table('transfer')
    anti.subtract(trans)
    test('symmetric part of second derivatives cancels',norm(sym),
         norm({k:v for k,v in total.items() if 'T' in kind(k)}))
    residual=Counter()
    for sig,group in split(anti).items():
        if sig in ('DDGGGG','DDGGR','DDRR','DGGGL','DGLR'):
            group=hooks(group)
        residual.update(group)
    test('bulk + boundary + form and Einstein residuals',norm(residual),norm(trans))
    back=collect((v,f) for k,c in trans.items() for v,f in restore(c,k))
    back.update(raw)
    back.subtract(initial(ALG))
    back.subtract(gravity())
    # Translate in the opposite direction after expanding J(R+K).
    translated=shift(gravity())
    back.update(translated)
    for n in range(4):
        rem=ztest({k:v for k,v in back.items() if nR(k)==n})
        test('full curvature identity R^'+str(n),norm(rem),
             norm(ztest({k:v for k,v in raw.items() if nR(k)==n})) if n<3 else norm(ztest(initial(['G2R3']))))
    test('shift inverse',norm(collect((v,k) for k,v in
         subtract(shift(translated,tuple(-c for c in SHIFT)),gravity()).items())),norm(translated))


def subtract(x,y):
    d=Counter(x)
    d.subtract(y)
    return d


if __name__=='__main__':
    t=time.monotonic()
    check_outputs()
    print(sum(checks),'/',len(checks),'seconds',time.monotonic()-t,'peak RSS',
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    sys.exit(not all(checks))
