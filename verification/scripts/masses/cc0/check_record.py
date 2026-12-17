"""Re-sum the one-scalar node records independently of the integration that produced the gravity record.

Run from the verification directory, after python3 setup_action.py:
    python3 -E -s -B scripts/masses/cc0/check_record.py      # about 1 s, 32 MB

Needs the 85 node records in data/R6/quad/ (nodes.txt and out_0.jsonl ... out_7.jsonl, checksums in r6data.py).
They are NOT part of this release; without them the program says so and exits with status 2.
Only the summation uses 60 digits. The saved class contractions use double precision.
Reads input/action/weights.txt (the 15 weights without the Chern-Simons pair, since X8 vanishes on this line) and
data/R6/c00_gravity.json.  Writes nothing.
"""
import json
import sys
from decimal import Decimal as D, getcontext
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import r6data  # noqa: E402

files = r6data.quad_files()
if files is None:
    print('node records not supplied in data/R6/quad/ (not part of this release): the replay is not run')
    raise SystemExit(2)

getcontext().prec = 60
pi = D('3.141592653589793238462643383279502884197169399375105820974945')
record = json.loads(r6data.gravity_path().read_text(), parse_float=D)
weights = {}
for line in (r6data.action_input().require_action() / 'weights.txt').read_text().splitlines():
    if line.strip() and not line.startswith(('#', 'C_')):  # X8 vanishes on this line
        name, weight = line.split()
        weights[name.replace('^', '')] = Fraction(weight)
assert len(weights) == 15, sorted(weights)
assert weights == {k: Fraction(v) for k, v in record['weights'].items() if not k.startswith('C_')}, \
    'input/action/weights.txt differs from the weights of the gravity record'

records = {}
for name, path in files.items():
    if not name.startswith('out_'):
        continue
    for line in path.read_text().splitlines():
        row = json.loads(line, parse_float=D)
        assert row['label'] not in records
        records[row['label']] = row
assert len(records) == 85

for m in (6, 7):
    lines = files['nodes.txt'].read_text().splitlines()
    nodes = {key: list(map(D, data)) for key, *data in map(str.split, lines) if key.startswith(f'G{m}_')}
    assert len(nodes) == m*m
    for i in range(2*m):
        for j in range(2*m):
            moment = sum(u**i * x**j * a*b for u, x, a, b in nodes.values())
            assert abs(moment - D(1)/((i+1)*(j+1))) < D('1e-32')
    frozen = record['per_class' if m == 7 else 'per_class_G6']
    assert weights.keys() == frozen.keys()
    for order in (4, 6, 8):
        values = dict.fromkeys(weights, D(0))
        for label, (u, x, a, b) in nodes.items():
            row = records[label]
            assert (u, x) == (D(row['u']), D(row['x'])) and weights.keys() == row['L'].keys()
            factor = -pi*a*b / (32*73728*((1-u)*x*(1-x)).sqrt())
            for key, weight in weights.items():
                density = sum(D(row['S'][i])*D(row['L'][key][order-i]) for i in range(order+1))
                values[key] += factor * weight.numerator * density / weight.denominator
        delta = sum(abs(v - frozen[k][str(order)]) for k, v in values.items())
        tolerance = record['uncertainty'][str(order)]
        assert delta < tolerance
        total = sum(values.values())
        if m == 7:
            target = record['coefficients'][str(order)]
            assert abs(total - target) < tolerance
            assert abs(total + values['g080'] - target) > tolerance  # double the unit G^8 weight
        print(f'G{m} order {order} sum {total:.12f} absolute class differences {delta:.3e}')
print('replay passed: both rules, orders 4, 6, 8')
