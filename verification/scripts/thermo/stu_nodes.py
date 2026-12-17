#!/usr/bin/python3
"""stu_nodes.py -- the local action at the quadrature nodes of an STU horizon, float64 after mp node data.

One JSON line per node: point, rule, node index, x = (x1, x2, x3, x4) (strings, 40 digits), weight, Dt, the per-class
float64 values (unit weight), the weighted total L, the 11d field-equation residuals and the Wick-parity defect.
With --cs instead the two pieces of A3 ^ X8 (stu_cs.py): L_ex, the fibre-G residual, kappa = G_coh, and
T7r = T7 (2 pi)^4 / (mu1 mu2 mu3) (about 10 s per node).  With --twin a second evaluation at the U(2)-equivalent point x2 <-> x4 split differently (A16 only) estimates the
float64 roundoff per node.

Points: A16 (two equal fluxes; stu_quad.rule2), B16 (four different fluxes; stu_quad.rule3, nodes 4 nd nt^2),
T (universal twist on the nodes of A16, control: L = 149760 at every node).
This is the driver that produced the node table data/R7/A16_nodes.json; the checks import bps_horizon, FLUX,
nodes2, evaluate_node and cs_node from it.  Run (one worker of n, from the verification directory):
  OPENBLAS_NUM_THREADS=1 python3 -E -s -B -u scripts/thermo/stu_nodes.py --point A16 --rule 12,10 \
      --worker 0/8 [--twin] > runs/R7/A16_r12x10_w0.jsonl
Cost (one core of an Apple M1 Max): about 17 s per node (twice with --twin) after a one-time set-up of 15 s; 1.3 GB per process (measured).
"""
import argparse, json, sys, time
from pathlib import Path
import mpmath as mp
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stu_eval as se      # noqa: E402
import stu_quad as sq      # noqa: E402

mp.mp.dps = 60
FLUX = {'A16': [sp.Rational(-7, 20), sp.Rational(-3, 5), sp.Rational(-9, 20), sp.Rational(-3, 5)],
        'B16': [sp.Rational(-1, 5), sp.Rational(-1, 2), sp.Rational(-3, 5), sp.Rational(-7, 10)],
        'T': [sp.Rational(-1, 2)] * 4}


def bps_horizon(point):
    if point == 'T':
        return se.horizon([mp.mpf(1) / 2] * 4, FLUX['T'])
    br = [b for b in se.branch(FLUX[point], mp.mp.dps) if b[2][0] == 1]     # Delta_1 > 1/2: the BPS branch of app:W2-tests
    assert len(br) == 1
    return se.horizon(br[0][0], FLUX[point])


def nodes2(h, nd, ny):
    X = h['X']
    assert abs(X[1] - X[3]) < mp.mpf(10) ** (-mp.mp.dps + 5) and abs(h['Q'][1] - h['Q'][3]) < mp.mpf(10) ** (-mp.mp.dps + 5)
    return sq.rule2(X[0], X[2], X[1], nd, ny)          # (x1, x3, s = x2 + x4)


def evaluate_node(h, x):
    mu = [mp.sqrt(v) for v in x[:3]]
    fr = se.node_frame(h, mu)
    e = se.eom(fr)
    par = se.parity_ok(fr, mp.mpf(10) ** -40)
    vals = se.fevaluate(se.real_tensors(fr))              # exact sum of float64 monomials times exact coefficients
    L = se.ftotal(vals)
    vals = {k: v for k, v in vals.items() if k != '_exact'}
    return dict(Dt=mp.nstr(fr['Dt'], 40), vals=vals, L=L, eom=[float(r) for r in e], parity=float(par), exact_sum=True)


def cs_node(h, x):
    """The two pieces of A3 ^ X8 at the node (stu_cs.py), at 40 digits."""
    import stu_cs as cs
    mu = [mp.sqrt(v) for v in x[:3]]
    fr = se.node_frame(h, mu)
    Lex, res, kap = cs.exact_part(h, fr, mu)
    T7 = cs.transgression(h, fr, mu)
    return dict(Dt=mp.nstr(fr['Dt'], 40), Lex=mp.nstr(Lex, 35), fibre_res=float(res), kappa=mp.nstr(kap, 35),
                T7r=mp.nstr(T7 / (mu[0] * mu[1] * mu[2]), 35))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--point', default='A16')
    ap.add_argument('--rule', default='12,10')
    ap.add_argument('--worker', default='0/1')
    ap.add_argument('--twin', action='store_true')
    ap.add_argument('--cs', action='store_true', help='the Chern-Simons pieces instead of the local action')
    a = ap.parse_args()
    nd, ny = map(int, a.rule.split(','))
    wi, wn = map(int, a.worker.split('/'))
    h = bps_horizon(a.point)
    # the twist has constant Dt: its control uses the node set of A16 (any normalized rule integrates a constant)
    if a.point == 'B16':
        nodes, wts = sq.rule3(h['X'], nd, ny)                 # x = (x1, x2, x3, x4) directly
    else:
        nodes, wts = nodes2(bps_horizon('A16') if a.point == 'T' else h, nd, ny)
    for k, (nd_k, w) in enumerate(zip(nodes, wts)):
        if k % wn != wi:
            continue
        t0 = time.time()
        if a.point == 'B16':
            x = list(nd_k)
        else:
            x1, x3, s = nd_k
            x = [x1, s / 2, x3, s / 2]
        rec = dict(point=a.point, rule=[nd, ny], node=k, x=[mp.nstr(v, 40) for v in x], w=mp.nstr(w, 40))
        if a.cs:
            rec.update(cs_node(h, x))
            rec['sec'] = round(time.time() - t0, 1)
            print(json.dumps(rec), flush=True)
            continue
        rec.update(evaluate_node(h, x))
        if a.twin:
            xt = [x1, s / 5, x3, 4 * s / 5]
            r2 = evaluate_node(h, xt)
            rec['twin'] = dict(x=[mp.nstr(v, 40) for v in xt], L=r2['L'], vals=r2['vals'], eom=r2['eom'])
        rec['sec'] = round(time.time() - t0, 1)
        print(json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()
