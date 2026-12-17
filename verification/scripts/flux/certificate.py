"""Give the full polynomial identity, retaining every Ricci correction."""
from pathlib import Path
import time
import resource
from fractions import Fraction as Q
from collections import Counter
from commute import canonical, relations, matrix, solve

from reduce_flux import action_input

# Disposable output: runs/R1/flux/ (data/R1/ holds the supplied copies that verify.py reads).
OUTPUT = action_input().run_dir('R1')/'flux'


def preference(k):
    # Prefer traces of R^2 and contracted pairs of G.
    g = [set(k[i:i+4]) for i in range(8,24,4)]
    links = sorted(len(a&b) for i,a in enumerate(g) for b in g[:i])
    return (-len(set(k[:4]) & set(k[4:8])), *[-n for n in links[::-1][:3]], k)


def format_fields(rs,gs):
    return ' '.join(['R:'+r for r in rs]+['G:'+g for g in gs])


def split(word,n):
    fields = tuple(word[i:i+4] for i in range(0,len(word),4))
    return fields[:n],fields[n:]


def resolve(name):
    keys,rows,target = relations(name)
    order = sorted(rows,key=lambda r:(rows[r][0]!='cyclic',len(r)))
    if name == 'g160':
        # R_abcd H_ai,gh H_cg,il H_bl,dh
        k,h = canonical(('abcd',),('aief','ghef','cgjk','iljk','blmn','dhmn'))
        assert h == 1
        choices = [k]
    else:
        choices = sorted(keys,key=preference)
    mat = matrix(keys,[*order,*[((k,1),) for k in choices],target.items()])
    ans,piv = solve(mat)
    size = (len(keys),sum(j<len(order) for j in piv))
    assert size == {'g160':(338,337), 'g240':(359,342)}[name]
    assert mat.cols-1 not in piv
    assert mat[:,list(piv)]*ans == mat[:,-1]
    # Output U:abijkl = [nabla_a,nabla_b] G_ijkl. Recover the
    # trace terms removed when projecting to the Ricci-free quotient.
    groups = [Counter() for _ in range(3)]
    for i,j in enumerate(piv):
        v = Q(ans[i])
        if not v:
            continue
        if j>=len(order):
            groups[0][format_fields(*split(choices[j-len(order)],int(name[1])))] += v
            continue
        kind,items = rows[order[j]]
        if kind=='cyclic':
            continue
        (r,*rest),gs = items[0]
        a,b,c,d = r
        g = next(g for g in gs if d in g)
        assert g[0]==d
        word = 'U:'+a+b+c+g[1:]+' '+format_fields(rest,[z for z in gs if z!=g])
        groups[1][word] += v
        for rs,gs in items:
            if any(len(set(z))<4 for z in rs):
                groups[2][format_fields(rs,gs)] -= v
    print(name,len(keys),len(rows),len(order)-sum(j<len(order) for j in piv),
          'dependent relations, output sizes',*[len(g) for g in groups])
    text = '# Unit weight. U:abijkl = [nabla_a,nabla_b] G_ijkl. Sum all three parts.\n'
    for label,group in zip(['explicit curvature','commutators','Ricci correction'],groups):
        text += '# '+label+'\n'
        text += ''.join(f'{str(v):>22}  {k}\n' for k,v in group.items() if v)
    return text


if __name__=='__main__':
    start = time.monotonic()
    OUTPUT.mkdir(exist_ok=True)
    for name in ('g160','g240'):
        (OUTPUT/(name+'.txt')).write_text(resolve(name))
    print('seconds',time.monotonic()-start,'peak RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
