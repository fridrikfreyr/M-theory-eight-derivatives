#!/usr/bin/python3
"""stu_node.py -- one node of the stored A16 table recomputed from the action (test entry point).

Part F of stu_unequal.py sums the stored node table data/R7/A16_nodes.json; it does not recompute it.  This script
recomputes one node with the code that produced the table (stu_nodes.py) and the action in input/action/:

  N0  the node and its weight are those of the level-set rule stu_quad.rule2, regenerated at 60 digits
  N1  11d field equations at the node; every class of the local action in float64 (exact coefficients, exact sum),
      and the weighted total L, against the stored values (relative 1e-9)
  N2  L against the exact evaluation in data/R7/A16_summary.json: every class evaluated exactly at the frame data
      rounded to 2^-K, by Chinese remainders (relative 1e-9; only for the certified node)
  N3  the A3 ^ X8 pieces L_ex, T7r and G_coh (stu_cs.py, 60 digits) against the stored 35-digit values (relative 1e-25)
  N4  control: the first coefficient of the G^8 class doubled changes that class beyond the tolerance of N1
  N5  control: the stored values of the next node fail N1

Default: node 85 of rule (12,10), the node of the exact certificate.  Options: --rule 16,12 --node 7 (N2 is then
skipped, as no certificate exists for that node).
Run (from the verification directory): OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/thermo/stu_node.py
(about 1 min after a set-up of 15 s; 1.3 GB).  Writes nothing.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stu_eval as se      # noqa: E402
import stu_nodes as sn     # noqa: E402
import stu_unequal as su   # noqa: E402   (paths and checksums of data/R7/, the loader of action_input)

TOL_FLOAT = 1e-9           # float64 against stored or exact values, as F5 and F6 of stu_unequal.py
TOL_CS = mp.mpf(10) ** -25 # 60-digit recomputation against the stored 35-digit strings
NPASS = NFAIL = 0


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def worst(vals, stored):
    """Largest relative deviation over the classes and the total."""
    dev = {c: rel(vals[c], stored['vals'][c]) for c in stored['vals']}
    return max(dev.values()), max(dev, key=dev.get)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rule', default='12,10')
    ap.add_argument('--node', type=int, default=85)
    a = ap.parse_args()
    t0 = time.time()
    ai = su._action_input()
    T = json.loads(ai.frozen(su.NODES, su.SHA256[su.NODES.name]).read_text())
    S = json.loads(ai.frozen(su.SUMMARY, su.SHA256[su.SUMMARY.name]).read_text())
    rows = {r['node']: r for r in T['rules'][a.rule]}
    row = rows[a.node]
    nd, ny = map(int, a.rule.split(','))

    h = sn.bps_horizon('A16')
    nodes, wts = sn.nodes2(h, nd, ny)
    x1, x3, s = nodes[a.node]
    w = wts[a.node]
    dx = max(abs(mp.mpf(row['x1']) - x1), abs(mp.mpf(row['x3']) - x3), abs(mp.mpf(row['s']) - s))
    dw = abs(mp.mpf(row['w']) / w - 1)
    claim('N0 node %d of rule %s: stored (x1, x3, s) = rule2 to %s, weight to relative %s; v1 = stored to %s'
          % (a.node, a.rule, mp.nstr(dx, 2), mp.nstr(dw, 2), mp.nstr(abs(mp.mpf(T['v1']) - h['v1']), 2)),
          dx < mp.mpf(10) ** -38 and dw < mp.mpf(10) ** -35 and abs(mp.mpf(T['v1']) - h['v1']) < mp.mpf(10) ** -38)
    x = [x1, s / 2, x3, s / 2]

    t1 = time.time()
    rec = sn.evaluate_node(h, x)
    dev, at = worst(rec['vals'], row)
    dL = rel(rec['L'], row['L'])
    claim('N1 field equations %s; 15 classes and L = %.6f recomputed: largest class deviation %.1e (%s), L %.1e '
          '(%.0f s)' % ([float('%.1e' % e) for e in rec['eom']], rec['L'], dev, at, dL, time.time() - t1),
          max(rec['eom']) < 1e-45 and dev < TOL_FLOAT and dL < TOL_FLOAT)

    C = S.get('crt')
    if C and C['rule'] == [nd, ny] and C['node'] == a.node:
        ex = float(mp.mpf(C['total']))
        claim('N2 L against the exact evaluation (K = %d, %d primes): %s, relative %.1e'
              % (C['K'], C['primes'], mp.nstr(mp.mpf(C['total']), 20), rel(rec['L'], ex)),
              C['stable'] and rel(rec['L'], ex) < TOL_FLOAT)
    else:
        print('      N2 skipped: the certificate is for node %s of rule %s' % (C and C['node'], C and C['rule']))

    t1 = time.time()
    cs = sn.cs_node(h, x)
    dcs = {k: abs(mp.mpf(cs[k]) / mp.mpf(row[k]) - 1) for k in ('Lex', 'T7r', 'kappa')}
    claim('N3 A3^X8 pieces recomputed: L_ex = %s, T7r = %s, G_coh = %s; relative deviations %s (%.0f s)'
          % (cs['Lex'][:16], cs['T7r'][:16], cs['kappa'][:16], [mp.nstr(v, 2) for v in dcs.values()], time.time() - t1),
          max(dcs.values()) < TOL_CS and cs['fibre_res'] < 1e-35)

    fr = se.node_frame(h, [mp.sqrt(v) for v in x[:3]])
    bad = se.fevaluate(se.real_tensors(fr), classes=['g080'], perturb=('g080', 0, 2))
    db = rel(bad['g080'], row['vals']['g080'])
    claim('N4 control: the first G^8 coefficient doubled moves the G^8 class by relative %.1e (> tolerance %.0e)'
          % (db, TOL_FLOAT), db > 100 * TOL_FLOAT)
    other = rows.get(a.node + 1) or rows[a.node - 1]
    dev2, at2 = worst(rec['vals'], other)
    claim('N5 control: the stored values of node %d differ by %.1e (%s)' % (other['node'], dev2, at2), dev2 > 100 * TOL_FLOAT)
    print('%d passed, %d failed (%.0f s)' % (NPASS, NFAIL, time.time() - t0))
    sys.exit(1 if NFAIL else 0)


if __name__ == '__main__':
    main()
