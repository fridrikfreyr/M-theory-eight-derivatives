"""r6data.py -- the supplied inputs of the real-mass checks (data/R6/), each read after checking its SHA-256.

    prediction()          data/R6/prediction_cc0.json, the predicted series (written by series.py; see the guide)
    gravity_path()        data/R6/c00_gravity.json, the integrated gravity record along (c,0,0)
    quad_files()          the optional node records data/R6/quad/ (not part of this release), or None if absent
    action_input()        scripts/action_input.py, loaded by path

Nothing here writes.  Standard library only.
"""
import importlib.util
import json
import sys
from pathlib import Path

VERIFICATION = Path(__file__).resolve().parents[2]
DATA = VERIFICATION / 'data' / 'R6'
PREDICTION_SHA256 = '2b4b1c99afcb8f0730e5d14edb90f0e2b0337d52c10728e080c6bf7880353131'
GRAVITY_SHA256 = '0f44ba7904be9906721440e91165bd9e2cb679462f81df8d09ba68233ef09e2b'
# The 85 node records from which c00_gravity.json was integrated: the node file ("label u x w_u w_x") and eight
# worker files (one JSON line per node).  They are not distributed with this release; check_record.py replays the
# quadrature if they are placed in data/R6/quad/ with exactly these checksums.
QUAD_SHA256 = {
    'nodes.txt': '5fd9ab77e8f1901a412fa4b69c94428bbc34ea24c795ba88b27d35b463b32ea6',
    'out_0.jsonl': 'db40a520a6207420f7758c9ecd6ef2e6642b817a618531c4ec4e974f5d947b25',
    'out_1.jsonl': '8f82ff355f796ddc4e3cd203b974f0a734b5b94c8ce7706bcd03e74e0aaedeec',
    'out_2.jsonl': 'ab5cd93c56bb0d76d2436498353b6d0389d41cecb9743ef4ca16a42652068590',
    'out_3.jsonl': 'c4185a5c716f7b1f4c79737ab8ae2fecdecec631f38615a33d9fd07178d831e6',
    'out_4.jsonl': 'd0be9a9cbd9f61094448a4385897c6eaf1545efe5c36ecef9220ec9b077513e8',
    'out_5.jsonl': '15dd38d7383744f8be81355b8672445e19970185cb5632d8458fdebb6b7c4bc4',
    'out_6.jsonl': '79aab929405582d52ff314f6e90d8c5bf1142ca1aff8ad1c1360fb67c96137eb',
    'out_7.jsonl': 'df6e30c6f9d4d0f3a9ea64ea44122a1db2ae19926c217b3850c9bdfd46ad7c16',
}


def action_input():
    name = 'verification_action_input'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, VERIFICATION / 'scripts' / 'action_input.py')
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def prediction_path():
    return action_input().frozen(DATA / 'prediction_cc0.json', PREDICTION_SHA256)


def prediction():
    return json.loads(prediction_path().read_text())


def gravity_path():
    return action_input().frozen(DATA / 'c00_gravity.json', GRAVITY_SHA256)


def quad_files():
    """{name: path} of the checked node records, or None if data/R6/quad/ is absent or empty.  A file that is
    present with another checksum, or a missing file of a partial set, stops with SetupError."""
    folder = DATA / 'quad'
    if not folder.is_dir() or not any(folder.iterdir()):
        return None
    ai = action_input()
    return {name: ai.frozen(folder / name, digest) for name, digest in QUAD_SHA256.items()}
