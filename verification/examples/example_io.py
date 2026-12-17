#!/usr/bin/env python3
"""example_io.py -- read the action through the shared reader and write only disposable output.

The weights and the monomials are read with scripts/fourd/evaluate.py, which checks input/action/ (written by
setup_action.py) before its first read.  The summary goes to runs/example/action_summary.txt; nothing else is
written, and the input is only read.  Needs NumPy (imported by evaluate.py).  Seconds.

    python3 -E -s -B examples/example_io.py          # from the verification directory, after setup_action.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts' / 'fourd'))
import evaluate as ev                                                     # noqa: E402

ai = ev._action_input()                       # scripts/action_input.py, as loaded by evaluate.py


def main():
    w = ev.weights()                          # checks input/action/ first; stops if it is missing or changed
    lines = ['# operator  monomials  weight  (conventions of the derivation, from input/action/)']
    total = 0
    for name in ai.translator().OPERATORS:
        n = len(ev.read(name))
        total += n
        lines.append('%-10s %5d  %s' % (name, n, w[name]))
    lines.append('total      %5d' % total)
    out = ai.output_path('example', 'action_summary.txt')   # runs/example/; a path outside it is refused
    out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('written', out.relative_to(ai.VERIFICATION))
    return 0 if total == 1637 else 1


if __name__ == '__main__':
    sys.exit(main())
