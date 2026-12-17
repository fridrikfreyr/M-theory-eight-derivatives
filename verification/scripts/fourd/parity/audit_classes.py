#!/usr/bin/env python3
"""audit_classes.py -- the sign of every monomial of the action under eleven-dimensional parity.

Parity: an orientation-reversing diffeomorphism P together with A3 -> -P*A3, with the orientation (eps^{0..10} = +1)
kept fixed.  A monomial with b four-form factors (G or nabla G, each counted once) and e Levi-Civita tensors then
changes by (-1)^(b+e); a Chern-Simons monomial (one C, one E) by (-1)^(1+1).  This script reads every monomial of the
class files input/action/*.txt (the files evaluate.py uses, written by setup_action.py) and checks, monomial by monomial:
  - every index letter occurs exactly twice (a complete contraction; no free index, no trace left implicit),
  - the derivative weight 2 #R + #G + 2 #D is 8 (C ^ X8: #C = 1, #R = 4, one E),
  - the parity sign (-1)^(#G + #D + #E + #C) is +1.
Index counting explains the last point: 4#R + 4#G + 5#D + 11#E is even, so #E = #D mod 2; the weight
2#R + #G + 2#D = 8 makes #G even; so #G + #D + #E = #G + (#D + #E) is even.  (A scalar of odd weight, such as G^3,
is odd.)  The audit checks the files, not the argument.
Control: a monomial with one more G (weight 9 would be needed) or a dropped E is reported with the opposite sign.
Usage (from the verification directory, after python3 setup_action.py):
    python3 -E -s -B scripts/fourd/parity/audit_classes.py
"""
import importlib.util, sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]                # the verification directory
_spec = importlib.util.spec_from_file_location('verification_action_input', ROOT / 'scripts' / 'action_input.py')
ai = sys.modules.get(_spec.name)
if ai is None:
    ai = importlib.util.module_from_spec(_spec); sys.modules[_spec.name] = ai; _spec.loader.exec_module(ai)
ACTION = ROOT / 'input/action'    # derivation conventions; checked by ai.require_action() before the first read
SLOTS = {'R': 4, 'G': 4, 'D': 5, 'E': 11, 'C': 3}
WEIGHT = {'R': 2, 'G': 1, 'D': 2, 'E': 0, 'C': 0}


def monomials(name):
    ai.require_action()
    out = []
    for line in (ACTION / (name + '.txt')).read_text().splitlines():
        if line.startswith('#') or not line.strip():
            continue
        c, *fs = line.split()
        out.append((Fraction(c.replace('//', '/')), [tuple(f.split(':')) for f in fs]))
    return out


def audit(fs):
    kinds = Counter(k for k, _ in fs)
    letters = Counter(c for _, s in fs for c in s)
    ok_slots = all(len(s) == SLOTS[k] for k, s in fs)
    closed = all(v == 2 for v in letters.values())
    w = sum(WEIGHT[k] for k, _ in fs)
    sign = (-1) ** (kinds['G'] + kinds['D'] + kinds['E'] + kinds['C'])
    return kinds, ok_slots and closed, w, sign


def main(argv=None):
    ai.require_action()
    names = sorted(f.stem for f in ACTION.glob('*.txt') if f.stem != 'weights')
    claims = []
    table = []
    for n in names:
        ms = monomials(n)
        res = [audit(fs) for _, fs in ms]
        kinds = sorted({tuple(sorted(k.items())) for k, *_ in res})
        closed = all(r[1] for r in res)
        ws = sorted({r[2] for r in res})
        signs = sorted({r[3] for r in res})
        nE = sorted({r[0]['E'] for r in res})
        nb = sorted({r[0]['G'] + r[0]['D'] for r in res})
        table.append((n, len(ms), nb, nE, ws, signs, closed))
        claims.append(('A ' + n, closed and ws == [8] and signs == [1]))
    print('%-10s %5s %-10s %-6s %-7s %-8s %s' % ('class', 'mono', 'b=#G+#D', '#E', 'weight', 'sign', 'closed'))
    for n, m, nb, nE, ws, signs, closed in table:
        print('%-10s %5d %-10s %-6s %-7s %-8s %s' % (n, m, nb, nE, ws, signs, closed))
    tot = sum(r[1] for r in table)
    print('%d monomials in %d files' % (tot, len(table)))
    # controls: one more G, one E dropped (the sign must flip; closure must fail for the dropped E)
    _, fs = monomials('Lodd')[0]
    k1, c1, w1, s1 = audit(fs + [('G', 'wxyz')])
    k2, c2, w2, s2 = audit([f for f in fs if f[0] != 'E'])
    claims.append(('A control: extra G flips the sign', s1 == -1))
    claims.append(('A control: dropping E opens indices and flips the sign', (not c2) and s2 == -1))
    for c, ok in claims:
        print('%s  %s' % ('PASS' if ok else 'FAIL', c))
    print('%d PASS, %d FAIL' % (sum(ok for _, ok in claims), sum(not ok for _, ok in claims)))
    return claims


if __name__ == '__main__':
    cl = main()
    sys.exit(0 if all(ok for _, ok in cl) else 1)
