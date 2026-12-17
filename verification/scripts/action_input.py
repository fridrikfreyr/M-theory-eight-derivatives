"""action_input.py -- the action as the verification scripts read it, and the places they may write.

The scripts evaluate the action in the conventions of the derivation (numerical symbol eps~^{01...10} = +1, the
Peeters-Plefka-Stern normalization of B32 and B33; see ../README.md, section on the translator).  setup_action.py
writes these files once, from ../action/ with ../tools/convention.py, into input/action/, and records the checksums of
its sources and of what it wrote in input/action.json.

    require_action()      input/action/ after checking that it is complete, in the conventions of the derivation,
                          unchanged since it was written and made from the present ../action/ and translator
    frozen(path, sha256)  a supplied input (data/<Rn>/...) after checking its checksum
    run_dir(task)         runs/<task>/, created if needed, for disposable output
    output_path(task, n)  a file name inside runs/<task>/; anything else is refused

A reader that opens files of input/action/ itself calls require_action() first.  Standard library only; Python 3.9+.
"""
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

VERIFICATION = Path(__file__).resolve().parents[1]
PUBLIC = VERIFICATION.parent
PUBLIC_ACTION = PUBLIC / 'action'
TRANSLATOR = PUBLIC / 'tools' / 'convention.py'
INPUT = VERIFICATION / 'input'
ACTION_DIR = INPUT / 'action'
STAMP = INPUT / 'action.json'
RUNS = VERIFICATION / 'runs'
SETUP = 'python3 setup_action.py'


class SetupError(RuntimeError):
    """input/action/ or a supplied input is missing, changed or in the wrong conventions."""


def translator():
    """../tools/convention.py, loaded by path."""
    name = 'verification_convention'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, TRANSLATOR)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def source_files():
    """The files of ../action/ that the translation reads: the seventeen operator files and weights.txt."""
    cv = translator()
    return [n + '.txt' for n in cv.OPERATORS] + ['weights.txt']


def stamp_of(action_dir):
    """The record written next to input/action/: checksums of the sources, the translator and the written files."""
    return {
        'convention': 'derivation',
        'translator': sha256(TRANSLATOR),
        'source': {n: sha256(PUBLIC_ACTION / n) for n in source_files()},
        'written': {n: sha256(Path(action_dir) / n) for n in sorted(os.listdir(action_dir))},
    }


def verify(action_dir=ACTION_DIR, stamp=STAMP):
    """None if action_dir is complete, in the conventions of the derivation, unchanged since setup_action.py wrote
    it, and made from the present ../action/ with the present translator; SetupError otherwise."""
    action_dir, stamp = Path(action_dir), Path(stamp)
    if not action_dir.is_dir() or not stamp.is_file():
        raise SetupError('%s is missing: run "%s" in %s first' % (action_dir, SETUP, VERIFICATION))
    rec = json.loads(stamp.read_text())
    cv = translator()
    try:
        conv = cv.identify(str(action_dir))
    except cv.ConventionError as e:
        raise SetupError('%s: %s' % (action_dir, e))
    if conv != 'derivation':
        raise SetupError('%s is in the conventions of the %s, not of the derivation' % (action_dir, conv))
    now = stamp_of(action_dir)
    if now['written'] != rec.get('written'):
        changed = sorted(set(now['written']) ^ set(rec.get('written', {}))) or sorted(
            n for n in now['written'] if now['written'][n] != rec['written'][n])
        raise SetupError('%s changed since it was written (%s): run "%s --rebuild"' % (action_dir, ', '.join(changed),
                                                                                       SETUP))
    if now['source'] != rec.get('source') or now['translator'] != rec.get('translator'):
        raise SetupError('../action/ or the translator changed since %s was written: run "%s --rebuild"'
                         % (action_dir, SETUP))


_VERIFIED = False


def require_action():
    """input/action/, checked once per process (see verify)."""
    global _VERIFIED
    if not _VERIFIED:
        verify()
        _VERIFIED = True
    return ACTION_DIR


def frozen(path, digest):
    """path, after checking that its SHA-256 is digest (a supplied input that must not change)."""
    path = Path(path)
    if not path.is_file():
        raise SetupError('%s is missing' % path)
    got = sha256(path)
    if got != digest:
        raise SetupError('%s has SHA-256 %s, expected %s' % (path, got, digest))
    return path


def run_dir(task):
    """runs/<task>/ (created if needed): the only place where a check writes."""
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', task):
        raise ValueError('task name %r' % task)
    d = RUNS / task
    d.mkdir(parents=True, exist_ok=True)
    return d


def output_path(task, name):
    """runs/<task>/<name>; a name that leaves runs/<task>/ is refused."""
    d = run_dir(task).resolve()
    p = (d / name).resolve()
    if d not in p.parents:
        raise ValueError('%s is outside %s' % (p, d))
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
