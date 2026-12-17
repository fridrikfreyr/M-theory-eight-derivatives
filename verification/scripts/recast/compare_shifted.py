"""Compare the table of the shifted-curvature form regenerated from the action with the published one.

    python3 scripts/recast/build.py        # writes runs/R1/recast/ (the algebraic terms and their bilinear table)
    python3 scripts/recast/remainder.py    # writes runs/R1/recast/shifted_bilinears.txt and shifted_extra.txt
    python3 scripts/recast/compare_shifted.py

run from the verification directory.  Both files are read with the parser of the paper's generator
(scripts/flux/shifted_table.py).  The check passes if the two tables have the same rows, coefficient by coefficient
and factor by factor, in the same order.  Control: the same comparison with one coefficient of the regenerated table
changed by 1/45 must fail.  The coefficients are exact rationals; the comparison is exact.  Standard library only.
"""
import importlib.util
import sys
from fractions import Fraction
from pathlib import Path

VERIFICATION = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


st = load('verification_shifted_table', VERIFICATION / 'scripts' / 'flux' / 'shifted_table.py')
ai = load('verification_action_input', VERIFICATION / 'scripts' / 'action_input.py')


def rows(path):
    r, _ = st.read_table(str(path), tokens_ok=st.TOKENS)
    return [(c, tuple(f)) for c, f, _ in r]


def mismatch(a, b):
    """Number of positions at which the two row lists differ (and the difference in length)."""
    return sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))


if __name__ == '__main__':
    published = st.SHIFTED_TABLE
    regenerated = ai.RUNS / 'R1' / 'recast' / 'shifted_bilinears.txt'
    if not regenerated.is_file():
        sys.exit('%s is missing: run scripts/recast/build.py and scripts/recast/remainder.py first' % regenerated)
    a, b = rows(published), rows(regenerated)
    bad = mismatch(a, b)
    c, f = b[0]
    control = mismatch(a, [(c + Fraction(1, 45), f)] + b[1:])
    print(f'published {len(a)} rows, regenerated {len(b)} rows; counts {st.counts([(c, f, 0) for c, f in a])}, '
          f'{st.counts([(c, f, 0) for c, f in b])}')
    ok = bad == 0 and control != 0
    print('PASS' if ok else 'FAIL', 'regenerated table = published table, row by row', 'mismatches', bad,
          'control', control)
    sys.exit(not ok)
