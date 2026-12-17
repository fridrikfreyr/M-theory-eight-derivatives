#!/usr/bin/env python3
"""setup_action.py -- write input/action/, the action in the conventions of the derivation, from ../action/.

    python3 setup_action.py              # write input/action/ once; on a repeat, check it and write nothing
    python3 setup_action.py --check      # check input/action/ only; never writes
    python3 setup_action.py --rebuild    # replace input/action/ (after ../action/ or the translator changed)
    python3 setup_action.py --selftest   # the guards of the translator, in a temporary directory; writes nothing here

Run from any directory.  ../action/ is only read.  The translation is ../tools/convention.py to-derivation; it is
written into a temporary directory inside input/, checked (seventeen operator files and weights.txt in the
conventions of the derivation: weights E 1/4, B32 16, B33 8/3, C_trR^4 -4, C_(trR^2)^2 1, all others 1), made read-only
and moved into place, with the checksums of its sources in input/action.json.  The shifted-curvature table
../action/shifted_bilinears.txt is the same in both conventions; it is not translated or copied, and the scripts that
need it read it from ../action/.  Standard library only; Python 3.9+.
"""
import os
import shutil
import stat
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
import importlib.util                                                   # noqa: E402

_spec = importlib.util.spec_from_file_location('verification_action_input', HERE / 'scripts' / 'action_input.py')
ai = importlib.util.module_from_spec(_spec)
sys.modules['verification_action_input'] = ai
_spec.loader.exec_module(ai)


def make_read_only(d):
    for p in Path(d).iterdir():
        os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    os.chmod(d, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)


def remove(d):
    """remove a directory written by this script (read-only)."""
    os.chmod(d, stat.S_IRWXU)
    shutil.rmtree(d)


def written_weights(d):
    """the weights as written, parsed as the readers of the derivation parse them (Fraction of each value)."""
    out = {}
    for line in (Path(d) / 'weights.txt').read_text().splitlines():
        if line.startswith('#') or not line.strip():
            continue
        name, val = line.split()
        out[name] = Fraction(val)
    return out


def build():
    """write input/action/ (and input/action.json) from ../action/; returns the temporary directory used."""
    cv = ai.translator()
    if cv.identify(str(ai.PUBLIC_ACTION)) != 'paper':
        raise ai.SetupError('%s is not in the conventions of the paper' % ai.PUBLIC_ACTION)
    bad = [n for n, _, same in cv.round_trip(str(ai.PUBLIC_ACTION)) if not same]
    if bad:
        raise ai.SetupError('round trip paper -> derivation -> paper fails for %s' % ', '.join(bad))
    ai.INPUT.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='.setup-', dir=ai.INPUT))
    try:
        out = tmp / 'action'
        cv.translate_dir(str(ai.PUBLIC_ACTION), str(out), 'to-derivation')
        w = written_weights(out)
        want = {cv.DERIVATION_SPELLING.get(n, n): cv.SIGNATURE['derivation'].get(n, Fraction(1)) for n in cv.OPERATORS}
        if w != want:
            raise ai.SetupError('written weights %s differ from the derivation weights %s' % (w, want))
        import json
        (tmp / 'action.json').write_text(json.dumps(ai.stamp_of(out), indent=1, sort_keys=True) + '\n')
        ai.verify(out, tmp / 'action.json')
        return tmp
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def install(tmp):
    os.rename(tmp / 'action', ai.ACTION_DIR)             # a directory is moved while it is still writable
    os.rename(tmp / 'action.json', ai.STAMP)
    os.rmdir(tmp)
    make_read_only(ai.ACTION_DIR)
    os.chmod(ai.STAMP, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def show():
    w = written_weights(ai.ACTION_DIR)
    print('weights of input/action/: ' + ', '.join('%s %s' % (n, w[n]) for n in
                                                    ('E', 'B32', 'B33', 'C_trR^4', 'C_(trR^2)^2')) + '; others 1')


def setup(rebuild=False):
    exists = ai.ACTION_DIR.exists() or ai.STAMP.exists()
    if exists and not rebuild:
        ai.verify()
        print('input/action/ is present and checked; nothing written')
        show()
        return 0
    tmp = build()
    if exists:
        if ai.ACTION_DIR.exists():
            remove(ai.ACTION_DIR)
        if ai.STAMP.exists():
            os.chmod(ai.STAMP, stat.S_IRUSR | stat.S_IWUSR)
            ai.STAMP.unlink()
    install(tmp)
    ai.verify()
    print('input/action/ written from ../action/ (derivation conventions) and checked')
    show()
    return 0


def selftest():
    """the translator's guards, exercised in a temporary directory outside this tree."""
    cv = ai.translator()
    src = str(ai.PUBLIC_ACTION)
    results = []

    def claim(ok, text):
        results.append(bool(ok))
        print('%s  %s' % ('PASS' if ok else 'FAIL', text))

    def refused(args, out):
        import contextlib
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = cv.main(args)
        return rc == 1 and 'refused' in err.getvalue() and not os.path.exists(out)

    with tempfile.TemporaryDirectory() as t:
        der, back = os.path.join(t, 'derivation'), os.path.join(t, 'back')
        claim(cv.main(['to-derivation', src, der]) == 0 and cv.identify(der) == 'derivation',
              'to-derivation of ../action/ is in the conventions of the derivation')
        want = {cv.DERIVATION_SPELLING.get(n, n): cv.SIGNATURE['derivation'].get(n, Fraction(1)) for n in cv.OPERATORS}
        claim(written_weights(der) == want, 'its weights.txt parses with Fraction under the names t8t8R^4, C_trR^4, '
              'C_(trR^2)^2 and has the derivation weights')
        claim(cv.main(['to-paper', der, back]) == 0 and all(
            cv.read_rows(os.path.join(back, n + '.txt'))[1] == cv.read_rows(os.path.join(src, n + '.txt'))[1]
            for n in cv.OPERATORS) and cv.read_weights(os.path.join(back, 'weights.txt'))
            == cv.read_weights(os.path.join(src, 'weights.txt')), 'to-paper of it gives ../action/ again')
        x = os.path.join(t, 'x')
        claim(refused(['to-derivation', der, x], x), 'control: a second to-derivation is refused, nothing written')
        claim(refused(['to-paper', src, x], x), 'control: to-paper of ../action/ is refused, nothing written')
        claim(refused(['to-derivation', src, der], der + '/t8t8R4.txt.none'),
              'control: an output directory that is not empty is refused')
        for name, (old, new) in {'perturbed': ('B32        1', 'B32        2'),
                                 'duplicated': ('t8t8R4     1', 't8t8R4     1\nt8t8R^4    1')}.items():
            bad = os.path.join(t, name)
            shutil.copytree(src, bad)
            p = os.path.join(bad, 'weights.txt')
            text = open(p).read()
            open(p, 'w').write(text.replace(old, new, 1))
            claim(text.count(old) == 1 and refused(['to-derivation', bad, x], x),
                  'control: a %s weight is refused, nothing written' % name)
        claim(refused(['to-paper', der, os.path.join(der, 'sub')], os.path.join(der, 'sub')),
              'control: an output inside the input is refused, nothing written')
    print('%d of %d passed' % (sum(results), len(results)))
    return 0 if all(results) else 1


def main(argv):
    try:
        if argv == ['--selftest']:
            return selftest()
        if argv == ['--check']:
            ai.verify()
            print('input/action/ is complete, in the conventions of the derivation, unchanged and made from ../action/')
            show()
            return 0
        if argv in ([], ['--rebuild']):
            return setup(rebuild=bool(argv))
    except ai.SetupError as e:
        print('setup_action.py: %s' % e, file=sys.stderr)
        return 1
    except ai.translator().ConventionError as e:
        print('setup_action.py: refused: %s' % e, file=sys.stderr)
        return 1
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
