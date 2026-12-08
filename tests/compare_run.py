import json
import math
import sys
from pathlib import Path

IGNORED_KEYS = {"video", "model", "source", "elapsed_sec"}

# noise tolerance
RTOL = 1e-6
ATOL = 1e-4

def _diff(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted((set(a) ^ set(b)) - IGNORED_KEYS):  # symmetric difference
            out.append(f"{path}.{key}: present only in one file")
        for key in sorted((set(a) & set(b)) - IGNORED_KEYS):
            _diff(a[key], b[key], f"{path}.{key}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, f'{path}[{i}]', out)
    elif isinstance(a, float) or isinstance(b, float):
        if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
            if a != b:
                out.append(f'{path}: {a!r} != {b!r}')
        elif math.isnan(a) and math.isnan(b):
            return
        elif not math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL):
            out.append(f'{path}: {a!r} != {b!r} (difference {abs(a - b):.3g})')
    elif a != b:
        out.append(f'{path}: {a!r} != {b!r}')

def compare_json(new_path, golden_path):
    """Returns the list of differences between 2 json-files"""
    out = []
    a = json.loads(Path(new_path).read_text())
    b = json.loads(Path(golden_path).read_text())
    _diff(a, b, "", out)
    return out

def compare_jsonl(new_path, golden_path):
    """Returns the list of differences between 2 jsonl-files"""
    out = []
    a = Path(new_path).read_text().splitlines()
    b = Path(golden_path).read_text().splitlines()
    if len(a) != len(b):
        out.append(f'Amount of rows {len(a)} != {len(b)}')
    for i, (la, lb) in enumerate(zip(a, b), start=1):
        _diff(json.loads(la), json.loads(lb), f'row {i}', out)
    return out

if __name__ == "__main__":
    new, golden = sys.argv[1], sys.argv[2]
    compare = compare_jsonl if new.endswith(".jsonl") else compare_json
    diffs = compare(new, golden)
    for d in diffs[:20]:
        print(d)

    print("Convergent" if not diffs else f'Divergences: {len(diffs)}')
    sys.exit(1 if diffs else 0)