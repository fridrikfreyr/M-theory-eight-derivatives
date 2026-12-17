"""points.py -- values of the operators of L_(1,6,0) and L_(0,8,0) on the smeared M2 _|_ M2 background, mod p.

For each jet point (u, v, A, B exact rationals, A and B traceless; seed = point number) the background of
branes.m2m2 is built exactly and every monomial of input/action/{g160,g080}.txt is evaluated with
scripts/fourd/evaluate.py modulo each prime (it checks input/action/ before reading it).  Output lines
    VAL <class> <point> <prime> <values of the monomials in file order, space separated>
    TIME <class> <point> <seconds>
Cost (measured 2026-12-16): geometry 2 s, g160 2 s, g080 34 s per point and prime; 0.45 GB.

Run:  OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -s -B -u scripts/noforce/points.py --class g080 --points 1-24 \
          --primes 699961,699953,699817,699757 --worker 0/6 > log
"""
import argparse, importlib.util, random, sys, time
from fractions import Fraction as Q
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import branes                                            # noqa: E402

_spec = importlib.util.spec_from_file_location('fourd_evaluate', HERE.parent / 'fourd' / 'evaluate.py')
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def jets(seed, n=6):
    """Rational harmonic jets at a point: u, v vectors, A, B symmetric traceless."""
    rng = random.Random(1000 + seed)

    def r():
        return Q(rng.randint(-12, 12), rng.randint(1, 6))

    def sym():
        M = [[Q(0)] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                M[i][j] = M[j][i] = r()
        t = sum(M[i][i] for i in range(n)) / n
        for i in range(n):
            M[i][i] -= t
        return M
    return [r() for _ in range(n)], [r() for _ in range(n)], sym(), sym()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--class', dest='cls', required=True)
    ap.add_argument('--points', required=True)
    ap.add_argument('--primes', required=True)
    ap.add_argument('--worker', default='0/1')
    a = ap.parse_args()
    lo, hi = map(int, a.points.split('-'))
    w, nw = map(int, a.worker.split('/'))
    primes = [int(x) for x in a.primes.split(',')]
    terms = ev.read(a.cls)
    for pt in range(lo, hi + 1):
        if pt % nw != w:
            continue
        t0 = time.time()
        u, v, A, B = jets(pt)
        R, G, DG = branes.m2m2(u, v, A, B)
        for p in primes:
            F = ev.Field(p)
            tens = {'R': F.tensor(R), 'G': F.tensor(G), 'D': F.tensor(DG)}
            vals = [ev.run(ev.prepare(fs), tens, F) for c, fs in terms]
            print('VAL', a.cls, pt, p, ' '.join(map(str, vals)), flush=True)
        print('TIME', a.cls, pt, round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
