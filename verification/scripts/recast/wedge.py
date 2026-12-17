"""Factor eight antisymmetrized slots of two fluxes."""
from algebra import *


def wedges(keys):
    for fs in keys:
        if any(f[0] not in "RG" for f in fs):
            continue
        for i,j in combinations(range(len(fs)),2):
            if fs[i][0]!="G" or fs[j][0]!="G": continue
            a,b = fs[i][2:],fs[j][2:]
            if set(a)&set(b):
                continue
            op,h = canon(tuple(f for l,f in enumerate(fs) if l not in (i,j))+('W:'+a+b,))
            if h:
                yield op


def expand_w(op):
    w = next(f[2:] for f in op if f[0]=='W')
    rest = tuple(f for f in op if f[0]!='W')
    for inds in combinations(range(1,8),3):
        order = [0,*inds]+[j for j in range(1,8) if j not in inds]
        a = ''.join(w[j] for j in order)
        yield parity(order),rest+('G:'+a[:4],'G:'+a[4:])


def extend(keys,rows):
    seen = set(keys)
    done = set()
    for op in wedges(keys):
        if op in done:
            continue
        done.add(op)
        col = collect(expand_w(op))
        if col:
            rows.setdefault(tuple(sorted(col.items())),('W',op))
            for f in col:
                if f not in seen:
                    keys.append(f)
                    seen.add(f)
    print('wedge',len(done),len(seen),len(rows),flush=True)
