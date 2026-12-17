"""First jets of a varying simple flux satisfying the form equations."""
from reduce_flux import ACTION, action_input, Counter, Q, contract, orientations, normalize
from itertools import product

def choices(d,h):
    m=d[0]
    for s in [m.lower(),m.upper()]:
        yield s, d[1:].upper(), 'u', s
        for j in range(1,5):
            g=(d[1:j]+h+d[j+1:]).upper()
            if s.isupper():
                yield s,g,'A',s+h.upper()+d[j]
            else:
                yield s,g,'B',s+d[j]+h.upper()

def variants(t,word):
    if t=='A' and word[0]==word[1]:
        yield 'u',word[2],1
    elif t=='B' and word[0]==word[1]:
        yield 'u',word[2],-1
    elif t=='u':
        yield 'u',word,1
    else:
        yield t,word,1
        yield t,word[1]+word[0]+word[2],1


def jets(name):
    out=Counter()
    action_input().require_action()
    for line in (ACTION/(name+'.txt')).read_text().splitlines():
        if not line or line.startswith('#'):continue
        c,*t=line.split()
        c=Q(c.replace('//','/'))
        rs=tuple(m[2:] for m in t if m[0]=='R')
        gs=tuple(m[2:].upper() for m in t if m[0]=='G')
        d,e=(m[2:] for m in t if m[0]=='D')
        for (_,x,t1,a),(_,y,t2,b) in product(choices(d,'w'),choices(e,'z')):
            indices=''.join(gs)+x+y+a+b
            if any(i.swapcase() in indices for i in indices):continue
            colored=tuple(''.join(i.upper() if i.upper() in indices else i for i in r) for r in rs)
            for legs,v in contract(colored+(a,b),gs+(x,y),c):
                r1,r2=legs[-2:]
                rep=min((j1+j2,normalize(r+i1+i2),k*h*f)
                        for r,k in (orientations(legs[0]) if rs else [('',1)])
                        for u,s,h in variants(t1,r1)
                        for w,m,f in variants(t2,r2)
                        for j1,i1,j2,i2 in [(u,s,w,m),(w,m,u,s)])
                out[rep[:2]]+=v*rep[2]
    return {key:v for key,v in out.items() if v}
