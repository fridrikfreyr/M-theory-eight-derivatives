"""Independent check of the exported identities by polarization of R."""
from collections import Counter, defaultdict
from itertools import product, permutations, groupby
from reduce_flux import Q, ACTION, action_input, sign

# The two certificates are supplied inputs (data/R1/, read only), checked against their SHA-256 before use.
# They are produced from the action by certificate.py, which writes its own copy to runs/R1/flux/.
OUTPUT = action_input().VERIFICATION/'data'/'R1'
SHA256 = {'g160': '4d490587343b4961b9d7bfddb7b497577812f0ae86666281e2c96818589325e8',
          'g240': '8d338bf15d0ee2fa2354e8500d4123410061d333ca1cab8732248b9672677b34'}


def expand(line):
    coeff,*fields = line.split()
    c = Q(coeff.replace('//','/'))
    rs = tuple(t[2:] for t in fields if t.startswith('R:'))
    gs = tuple(t[2:] for t in fields if t.startswith('G:'))
    if fields[0].startswith('U:'):
        a,b,*free = fields[0][2:]
        for i,f in enumerate(free):
            g = ''.join(free[:i]+['z']+free[i+1:])
            yield c,(a+b+f+'z',)+rs,(g,)+gs
    else:
        yield c,rs,gs


def pairings(rs):
    # Polarize in two independent symmetric matrices. Every algebraic
    # curvature is spanned by h_ac h_bd - h_ad h_bc.
    for order in permutations(rs):
        for flips in product((0,1),repeat=len(rs)):
            links = defaultdict(list)
            for i,((a,b,c,d),flip) in enumerate(zip(order,flips)):
                if flip:
                    c,d = d,c
                for x,y in [(a,c),(b,d)]:
                    links[x].append((y,str(i)))
                    links[y].append((x,str(i)))
            yield (-1)**sum(flips),links


def networks(gs,links):
    if any(len(set(g))<4 for g in gs):
        return None,0
    # Walk along matrix strings. Each open end is attached to a G.
    ends = defaultdict(list)
    for i,g in enumerate(gs):
        for a in g:
            ends[a].append(i)
    dest = {}
    for a,vertices in ends.items():
        if len(vertices)==2:
            i,j = vertices
            dest[i,a] = j,'',a
            dest[j,a] = i,'',a
        elif links[a]:
            i, = vertices
            b,word = walk(a,links)
            j, = ends[b]
            if i==j and word==word[::-1]:
                return None,0
            dest[i,a] = j,word,a+b
            dest[j,b] = i,word[::-1],a+b
    loops = []
    for a in links:
        if links[a]:
            b,w = walk(a,links)
            assert b==a
            loops.append(min(v[k:]+v[:k] for v in (w,w[::-1]) for k in range(len(w))))
    # Distinguish vertices by their incident chains and neighbours.
    col = [0]*len(gs)
    for _ in range(3):
        lab = [tuple(sorted((word,col[j]) for j,word,_ in (dest[i,a] for a in g)))
               for i,g in enumerate(gs)]
        col = [sorted(lab).index(t) for t in lab]
    groups = [list(permutations(t)) for _,t in groupby(
        sorted(range(len(gs)),key=col.__getitem__),key=col.__getitem__)]
    best = None
    for perm in product(*groups):
        order = sum(perm,())
        key,h = [],1
        for i in order:
            edges = [(order.index(j),w,label) for j,w,label in (dest[i,a] for a in gs[i])]
            h *= sign(edges)
            key.extend((j,w) for j,w,label in sorted(edges))
        if best is None or key<best:
            best,parity = key,h
        elif key==best and parity!=h:
            return None,0
    return (tuple(sorted(loops)),tuple(best)),parity


def walk(a,links):
    w = ''
    while links[a]:
        b,label = links[a].pop()
        links[b].remove((a,label))
        w += label
        a = b
    return a,w


def compare(name):
    diff = Counter()
    control = None
    ai = action_input()
    files = [(ai.require_action()/(name+'.txt'),1),(ai.frozen(OUTPUT/(name+'.txt'),SHA256[name]),-1)]
    for path,m in files:
        directory = ACTION if m==1 else OUTPUT
        for line in path.read_text().splitlines():
            if line.startswith('#') or not line:
                continue
            for c,rs,gs in expand(line):
                for s,links in pairings(rs):
                    key,h = networks(gs,links)
                    if h:
                        diff[key] += m*c*s*h
            if directory==ACTION and control is None:
                control = max(map(abs,diff.values()))
    return max(map(abs,diff.values())),control


if __name__=='__main__':
    for name in ('g160','g240'):
        print(name,compare(name))
