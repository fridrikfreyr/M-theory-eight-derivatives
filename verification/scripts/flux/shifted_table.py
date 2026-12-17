"""Reader of the table of the shifted-curvature form, ../action/shifted_bilinears.txt (paper, app:shifted).

The table lists the 74 contractions of Q(R~) (fourteen with two factors X and -464/45 T(R~) with one) and of
L~_(0,8,0) (59 without X), one per line: an exact rational coefficient (written p//q) followed by the factors,
X:abcd = shifted curvature, H:abcd = H_ab,cd, M:ab, N:abcdef = N_abc,def and S (a factor without indices).  Every
index letter occurs exactly twice and is summed.  The table contains no epsilon and no weights, so it is the same
in the conventions of the paper and of the derivation; it is read as published, not translated or copied.

read_table, parse_coeff, check_indices and die are the functions with which the appendix app:shifted of the paper
was generated from this table, copied without change of logic (only the program name in the error message differs).

    python3 scripts/flux/shifted_table.py      # from the verification directory: reads the table, prints the counts

Standard library only; Python 3.9+.
"""
import os
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]                # the verification directory
SHIFTED_TABLE = ROOT.parent / 'action' / 'shifted_bilinears.txt'   # = action_input.PUBLIC_ACTION / 'shifted_bilinears.txt'
TOKENS = {'X', 'H', 'M', 'N', 'S'}


def die(msg):
    sys.exit("shifted_table.py: ERROR: " + msg)


def parse_coeff(s):
    try:
        return Fraction(s.replace("//", "/"))
    except ValueError:
        die("cannot parse coefficient %r" % s)


def check_indices(facs, where):
    cnt = Counter("".join(f.partition(":")[2] for f in facs))
    bad = [k for k, v in cnt.items() if v != 2]
    if bad:
        die("%s: indices %s do not appear exactly twice" % (where, bad))


def read_table(path, tokens_ok=None):
    """Rows (coefficient, factors, line number) and comment lines of a data file."""
    rows, hdr = [], []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                hdr.append((ln, s))
                continue
            parts = s.split()
            facs = parts[1:]
            check_indices(facs, "%s:%d" % (os.path.basename(path), ln))
            if tokens_ok is not None:
                for t in facs:
                    if t.partition(":")[0] not in tokens_ok:
                        die("%s:%d: unexpected factor %r" % (path, ln, t))
            rows.append((parse_coeff(parts[0]), facs, ln))
    return rows, hdr


def counts(rows):
    """Numbers of rows with two, one and no factor X: (14, 1, 59) for the published table."""
    nx = [sum(f.startswith('X:') for f in facs) for _, facs, _ in rows]
    return nx.count(2), nx.count(1), nx.count(0)


if __name__ == '__main__':
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else SHIFTED_TABLE
    rows, hdr = read_table(str(path), tokens_ok=TOKENS)
    n2, n1, n0 = counts(rows)
    lin = [c for c, facs, _ in rows if sum(f.startswith('X:') for f in facs) == 1]
    print(f'{path.name}: {len(rows)} rows, {len(hdr)} comment lines; with two X: {n2}, one X: {n1} '
          f'(coefficient {", ".join(map(str, lin))}), no X: {n0}')
    ok = (n2, n1, n0) == (14, 1, 59) and lin == [Fraction(-464, 45)]
    print('PASS' if ok else 'FAIL', 'counts 14, 1, 59 and T coefficient -464/45 of app:shifted')
    sys.exit(not ok)
