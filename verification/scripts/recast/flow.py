"""Integration by parts, with the surface current retained."""
from wedge import *


def integrate(c,fields):
    u = next(f for f in fields if f[0]=='U')
    rest = tuple(f for f in fields if f!=u)
    a,b = u[2:4]
    for x,y,k in [(a,b,c),(b,a,-c)]:
        d = 'D:'+y+u[4:]
        yield k,rest+(d,'V:'+x)
        for i,f in enumerate(rest):
            g = {'R':'L','G':'D'}[f[0]]+':'+x+f[2:]
            yield -k,rest[:i]+rest[i+1:]+(g,d)


def move_w(c,fields):
    w = next(f for f in fields if f[0]=='W')
    rest = tuple(f for f in fields if f!=w)
    a = fresh(fields,4)
    eps = 'E:'+w[2:]+a[:3]
    yield -c/6,rest+(eps,'D:'+a[3]*2+a[:3])
    yield c/6,rest+(eps,'F:'+a[:3])


def descend(extra):
    for fs,c in extra.items():
        if any(f[0]=='U' for f in fs):
            yield from integrate(c,fs)
        elif any(f[0]=='W' for f in fs):
            yield from move_w(c,fs)
        else:
            yield c,fs


def kind(k):
    return ''.join(sorted(f[0] for f in k))


def split(d):
    groups = defaultdict(Counter)
    for fs,c in d.items():
        if c:
            groups[kind(fs)][fs] = c
    return groups


def report(d):
    for key,v in sorted(split(d).items()):
        print(key,*stats(v),float(max(map(abs,v.values()))),flush=True)


def bianchi(fields):
    for i,f in enumerate(fields):
        rest = fields[:i]+fields[i+1:]
        if f[0]=='D':
            s = f[2:]
            yield collect(((-1)**j,rest+('D:'+a+s[:j]+s[j+1:],)) for j,a in enumerate(s))
        if f[0] in ('R','L'):
            a,b,c,d=f[-4:]
            yield collect((1,rest+(f[:-4]+w,)) for w in (a+b+c+d,a+c+d+b,a+d+b+c))
        if f[0]=='L':
            for r in (f[3:],f[5:]+f[3:5]):
                a,b,c = f[2]+r[:2]
                yield collect((1,rest+('L:'+s+r[2:],)) for s in (a+b+c,b+c+a,c+a+b))


def trace_d(fs):
    return sum(f[2] in f[3:] for f in fs if f[0]=='D')


def hooks(d):
    keys=list(d)
    seen=set(keys)
    rows={}
    for k in keys:
        for v in bianchi(k):
            if v:
                rows[tuple(sorted(v.items()))]=1
                for f in v:
                    if f not in seen:
                        keys.append(f)
                        seen.add(f)
    reps=sorted(keys,key=lambda fs:(fs not in d,-trace_d(fs),-abs(d[fs]),fs))
    mat=sparse(keys,[*rows,*[((k,1),) for k in reps],d.items()])
    x,piv=solve(mat)
    return Counter({reps[j-len(rows)]:v for j,v in x.items() if j>=len(rows)})
