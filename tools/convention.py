#!/usr/bin/env python3
"""convention.py -- translate the action files between the conventions of the paper and those of the derivation.

The files in action/ are in the conventions of the paper: every monomial enters the action with sqrt(-g), and the
factor E:abcdefghijk is the alternating tensor eps^{a_1...a_11} with eps_{01...10} = +sqrt(-g), so that
eps^{01...10} = -1/sqrt(-g).  The coefficients are those printed in the appendix of the paper on the full
eight-derivative action (label app:action).

The code that derived the action works in slightly different conventions, which are more convenient for the
computation of amplitudes:

  1. E:abcdefghijk is the numerical symbol, eps~^{01...10} = +1, and a monomial containing it is a density, which
     enters the action without sqrt(-g).  Since eps~ = -sqrt(-g) eps (mostly-plus signature, det g < 0), the
     coefficient of every such monomial changes sign.  For the two Chern-Simons monomials the sign is carried by the
     weight instead (paper: 4 and -1; derivation: -4 and 1), and the monomials keep the coefficient 1.
  2. The files of L_(2,2,2) (B32) and L_(0,4,4) (B33) are kept with the normalization of the structures of
     Peeters-Plefka-Stern, with weights 16 and 8/3; in the paper these weights are absorbed into the coefficients.
  3. Plane waves are real, e^{k.x}, so that derivatives become momenta without a factor i; the four-graviton
     amplitude of t8t8R^4 is then -192 stu M_tree instead of the paper's +192 stu M_tree.  This concerns amplitudes
     only: the action, and therefore these files, do not depend on it.

The weights identify the convention of a directory: E 1/4 in both; B32, B33 1 and the Chern-Simons weights 4, -1 in
the paper's; B32 16, B33 8/3 and -4, 1 in the derivation's; every other weight 1.  Before anything is written, the
input must hold exactly the seventeen operator files and their weights, in the convention the direction starts from,
and the output directory must be new or empty and must not overlap the input; otherwise nothing is written.  This
guards against converting twice, in the wrong direction or in place.  It checks the convention, not the coefficients.

Operator files are written with coefficients p//q in both directions.  weights.txt is written in the spelling of its
convention: in the paper's with p//q and the names of the operator files; in the derivation's with p/q and the names
t8t8R^4, C_trR^4, C_(trR^2)^2 that the derivation's own files use, which is the form the derivation's readers parse.
Both spellings are accepted on input.

Python 3 standard library only.

    python3 convention.py to-derivation  ACTION_DIR OUT_DIR   # paper -> derivation conventions
    python3 convention.py to-paper       ACTION_DIR OUT_DIR   # derivation -> paper conventions
    python3 convention.py check          ACTION_DIR           # paper conventions?  round trip paper -> derivation -> paper
    python3 convention.py identify       ACTION_DIR           # which convention a directory is in
"""
import os
import shutil
import sys
import tempfile
from fractions import Fraction

# the operator files, in the order of the appendix of the paper
OPERATORS = ("t8t8R4", "E", "B32", "B33", "Lodd", "C_trR4", "C_trR2sq", "G2R3", "g231", "g142", "g053",
             "g240", "g151", "g062", "g160", "g071", "g080")
WITH_EPS = ("Lodd", "C_trR4", "C_trR2sq", "g231", "g053", "g151", "g071")   # parity odd: every monomial has E
CHERN_SIMONS = ("C_trR4", "C_trR2sq")
ABSORBED = {"B32": Fraction(16), "B33": Fraction(8, 3)}   # derivation weight absorbed into the paper's coefficients
ALIAS = {"t8t8R^4": "t8t8R4", "C_trR^4": "C_trR4", "C_(trR^2)^2": "C_trR2sq"}   # derivation spelling in weights.txt
DERIVATION_SPELLING = {v: k for k, v in ALIAS.items()}
NOT_OPERATORS = ("weights.txt", "shifted_bilinears.txt")
CONVENTIONS = ("paper", "derivation")
SOURCE = {"to-derivation": "paper", "to-paper": "derivation"}
# the weights that are not 1, by convention
SIGNATURE = {
    "paper": {"E": Fraction(1, 4), "B32": Fraction(1), "B33": Fraction(1), "C_trR4": Fraction(4),
              "C_trR2sq": Fraction(-1)},
    "derivation": {"E": Fraction(1, 4), "B32": Fraction(16), "B33": Fraction(8, 3), "C_trR4": Fraction(-4),
                   "C_trR2sq": Fraction(1)},
}


class ConventionError(ValueError):
    """The input is not a complete action directory in the expected convention, or the output is unsafe."""


def parse_coeff(s):
    if "//" in s:
        p, q = s.split("//")
        return Fraction(int(p), int(q))
    return Fraction(s)


def format_coeff(c):
    return "%d" % c.numerator if c.denominator == 1 else "%d//%d" % (c.numerator, c.denominator)


def format_weight(c, convention):
    return format_coeff(c) if convention == "paper" else str(c)


def read_rows(path):
    """(comment lines, [(coefficient, [factors])]) of one operator file."""
    comments, rows = [], []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                comments.append(s)
                continue
            parts = s.split()
            rows.append((parse_coeff(parts[0]), parts[1:]))
    return comments, rows


def read_weights(path):
    """{operator file name: weight}; either spelling of the names, p/q or p//q; a name given twice is an error."""
    w = {}
    with open(path) as f:
        for n, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) != 2:
                raise ConventionError("%s:%d: expected 'name weight', found %r" % (path, n, s))
            name = ALIAS.get(parts[0], parts[0])
            if name in w:
                raise ConventionError("%s:%d: weight of %s given twice (%s)" % (path, n, name, parts[0]))
            w[name] = parse_coeff(parts[1])
    return w


def has_eps(rows):
    flags = {any(f.startswith("E:") for f in facs) for _, facs in rows}
    if len(flags) != 1:
        raise ValueError("a file mixes monomials with and without E")
    return flags.pop()


def convention_of(weights):
    """'paper' or 'derivation', from a complete set of weights; ConventionError otherwise."""
    missing = sorted(set(OPERATORS) - set(weights))
    extra = sorted(set(weights) - set(OPERATORS))
    if missing or extra:
        raise ConventionError("weights.txt: missing %s, unexpected %s" % (missing or "none", extra or "none"))
    others = [n for n in OPERATORS if n not in SIGNATURE["paper"] and weights[n] != 1]
    if others:
        raise ConventionError("weights.txt: weight not 1 for %s" % ", ".join(
            "%s (%s)" % (n, weights[n]) for n in others))
    for conv in CONVENTIONS:
        if all(weights[n] == v for n, v in SIGNATURE[conv].items()):
            return conv
    found = ", ".join("%s %s" % (n, weights[n]) for n in SIGNATURE["paper"])
    raise ConventionError("weights.txt: %s is neither the paper's (%s) nor the derivation's (%s)" % (
        found, ", ".join("%s %s" % kv for kv in SIGNATURE["paper"].items()),
        ", ".join("%s %s" % kv for kv in SIGNATURE["derivation"].items())))


def operator_names(action_dir):
    return sorted(fn[:-4] for fn in os.listdir(action_dir) if fn.endswith(".txt") and fn not in NOT_OPERATORS)


def load(action_dir):
    """(convention, weights, {name: (comments, rows)}) of a complete action directory; ConventionError otherwise."""
    if not os.path.isdir(action_dir):
        raise ConventionError("%s is not a directory" % action_dir)
    names = operator_names(action_dir)
    if sorted(names) != sorted(OPERATORS):
        raise ConventionError("%s: operator files missing %s, unexpected %s" % (
            action_dir, sorted(set(OPERATORS) - set(names)) or "none", sorted(set(names) - set(OPERATORS)) or "none"))
    wpath = os.path.join(action_dir, "weights.txt")
    if not os.path.isfile(wpath):
        raise ConventionError("%s: no weights.txt" % action_dir)
    weights = read_weights(wpath)
    conv = convention_of(weights)
    ops = {}
    for name in OPERATORS:
        comments, rows = read_rows(os.path.join(action_dir, name + ".txt"))
        if not rows:
            raise ConventionError("%s.txt has no monomials" % name)
        try:
            eps = has_eps(rows)
        except ValueError as e:
            raise ConventionError("%s.txt: %s" % (name, e))
        if eps != (name in WITH_EPS):
            raise ConventionError("%s.txt: monomials %s E, expected %s" % (
                name, "with" if eps else "without", "with" if name in WITH_EPS else "without"))
        ops[name] = (comments, rows)
    return conv, weights, ops


def identify(action_dir):
    """The convention of a complete action directory ('paper' or 'derivation'); ConventionError otherwise."""
    return load(action_dir)[0]


def translate(name, rows, weight, direction):
    """Rows and weight of one operator in the other convention; direction is 'to-paper' or 'to-derivation'."""
    s = -1 if has_eps(rows) else 1
    if name in CHERN_SIMONS:
        return list(rows), s * weight
    a = ABSORBED.get(name, Fraction(1))
    if direction == "to-paper":
        return [(s * a * c, f) for c, f in rows], weight / a
    if direction == "to-derivation":
        return [(s * c / a, f) for c, f in rows], weight * a
    raise ValueError(direction)


def convert(action_dir, direction):
    """{name: (comments, rows, weight)} of every operator, translated.  The input must be complete and in the
    convention the direction starts from (ConventionError otherwise)."""
    if direction not in SOURCE:
        raise ValueError(direction)
    conv, weights, ops = load(action_dir)
    if conv != SOURCE[direction]:
        raise ConventionError("%s is in the conventions of the %s; %s needs the conventions of the %s "
                              "(converted already, or the wrong direction)" % (action_dir, conv, direction,
                                                                                SOURCE[direction]))
    out = {}
    for name in OPERATORS:
        comments, rows = ops[name]
        new_rows, w = translate(name, rows, weights[name], direction)
        out[name] = (comments, new_rows, w)
    target = "derivation" if direction == "to-derivation" else "paper"
    if convention_of({n: v[2] for n, v in out.items()}) != target:      # cannot happen: translate is fixed
        raise AssertionError("translation did not reach the %s conventions" % target)
    return out


def _inside(a, b):
    a, b = os.path.realpath(a), os.path.realpath(b)
    return a == b or a.startswith(b.rstrip(os.sep) + os.sep)


def check_output_dir(action_dir, out_dir):
    """ConventionError unless out_dir is new or empty and neither contains nor lies inside action_dir."""
    if _inside(out_dir, action_dir) or _inside(action_dir, out_dir):
        raise ConventionError("output %s overlaps the input %s (in-place conversion refused)" % (out_dir, action_dir))
    if os.path.lexists(out_dir) and not (os.path.isdir(out_dir) and not os.path.islink(out_dir)):
        raise ConventionError("output %s exists and is not a directory" % out_dir)
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        raise ConventionError("output %s is not empty (repeated conversion refused; use a new directory)" % out_dir)


def write_dir(ops, out_dir, convention_line):
    """Write the operator files and weights.txt into out_dir (convention_line names the target convention)."""
    convention = "paper" if convention_line.startswith("paper") else "derivation"
    os.makedirs(out_dir, exist_ok=True)
    for name, (comments, rows, _) in ops.items():
        with open(os.path.join(out_dir, name + ".txt"), "w") as f:
            f.write("# %s; translated by convention.py (%s)\n" % (name, convention_line))
            for c, facs in rows:
                f.write("%-14s %s\n" % (format_coeff(c), " ".join(facs)))
    with open(os.path.join(out_dir, "weights.txt"), "w") as f:
        f.write("# operator  weight  (%s)\n" % convention_line)
        for name, (_, _, w) in ops.items():
            label = DERIVATION_SPELLING.get(name, name) if convention == "derivation" else name
            f.write("%-12s %s\n" % (label, format_weight(w, convention)))


def translate_dir(action_dir, out_dir, direction):
    """Check the input and the output directory, translate, and write the result into out_dir.  It is assembled in a
    temporary directory next to out_dir and moved into place, so that nothing is left behind on failure."""
    check_output_dir(action_dir, out_dir)
    ops = convert(action_dir, direction)
    label = "paper conventions" if direction == "to-paper" else "derivation conventions"
    parent = os.path.dirname(os.path.abspath(out_dir))
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".convention-", dir=parent)
    try:
        staged = os.path.join(tmp, "out")
        write_dir(ops, staged, label)
        target = "paper" if direction == "to-paper" else "derivation"
        if identify(staged) != target:                                   # the written files, read back
            raise AssertionError("written files are not in the %s conventions" % target)
        check_output_dir(action_dir, out_dir)                            # nothing appeared meanwhile
        if os.path.isdir(out_dir):
            os.rmdir(out_dir)                                            # empty, as checked
        os.rename(staged, out_dir)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return ops


def round_trip(action_dir):
    """[(name, number of monomials, identical?)] for paper -> derivation -> paper, in memory."""
    _, w0, ops = load(action_dir)
    there = convert(action_dir, "to-derivation")
    out = []
    for name in OPERATORS:
        _, rows, w = there[name]
        back, wb = translate(name, rows, w, "to-paper")
        orig = ops[name][1]
        out.append((name, len(orig), back == orig and wb == w0[name]))
    return out


def main(argv):
    try:
        if len(argv) == 2 and argv[0] == "identify":
            conv = identify(argv[1])
            print("%s: complete, conventions of the %s (weights %s)" % (argv[1], conv, ", ".join(
                "%s %s" % (n, format_weight(v, conv)) for n, v in SIGNATURE[conv].items())))
            return 0
        if len(argv) == 2 and argv[0] == "check":
            conv = identify(argv[1])
            if conv != "paper":
                raise ConventionError("%s is in the conventions of the %s; check needs those of the paper"
                                      % (argv[1], conv))
            print("convention: %s holds the 17 operator files, in the conventions of the paper" % argv[1])
            ok = True
            for name, n, same in round_trip(argv[1]):
                ok &= same
                print("%-10s %4d terms  %s" % (name, n, "round trip identical" if same else "ROUND TRIP FAILED"))
            print("PASS" if ok else "FAIL")
            print("(a check of the conventions and of the translation; the coefficients are not compared with "
                  "the paper)")
            return 0 if ok else 1
        if len(argv) == 3 and argv[0] in SOURCE:
            translate_dir(argv[1], argv[2], argv[0])
            return 0
    except ConventionError as e:
        print("convention.py: refused: %s" % e, file=sys.stderr)
        return 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
