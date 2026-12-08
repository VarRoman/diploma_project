"""
Unit tests for compare_run: the comparator must accept noise and catch real changes.
Fast, no pipeline, no video, no GPU.
"""

import json
import math
from pathlib import Path

import pytest

from compare_run import ATOL, compare_json, compare_jsonl

golden = Path(__file__).resolve().parent / 'golden'

BASE = {'frames': 1135,
        'speed_max': 31.06,
        'ok': True,
        'tracks': [{"id": 1, "z": 2.5}]}

def write_json(path, data):
    path.write_text(json.dumps(data))
    return path

@pytest.mark.parametrize(
    ('change', 'should_differ'),
    [
        pytest.param(lambda d: d, False, id="identical"),
        pytest.param(lambda d: d.update(speed_max=31.06 + ATOL / 10), False, id="float-within-tolerance"),
        pytest.param(lambda d: d.update(speed_max=31.06 + ATOL * 10), True, id="float-beyond-tolerance"),
        pytest.param(lambda d: d.update(frames=1136), True, id="int-changed"),
        pytest.param(lambda d: d.update(ok=False), True, id="bool-changed"),
        pytest.param(lambda d: d.pop("frames"), True, id="key-missing"),
        pytest.param(lambda d: d.update(extra=1), True, id="key-added"),
        pytest.param(lambda d: d.update(video="/elsewhere.mp4"), False, id="ignored-key"),
        pytest.param(lambda d: d["tracks"].append({"id": 2, "z": 1.0}), True, id="list-longer"),
        pytest.param(lambda d: d["tracks"][0].update(z=9.9), True, id="nested-float-changed"),
    ],
)
def test_compare_json_cases(tmp_path, change, should_differ):
    new = json.loads(json.dumps(BASE)) # deep copy
    change(new)
    diffs = compare_json(
        write_json(tmp_path / 'new.json', new),
             write_json(tmp_path / "golden.json", BASE)
    )
    assert bool(diffs) == should_differ, diffs

def test_nan_equals_nan(tmp_path):
    a = write_json(tmp_path / 'a.json', {'x': math.nan})
    b = write_json(tmp_path / 'b.json', {'x': math.nan})
    assert compare_json(a, b) == []

def test_jsonl_different_row_count(tmp_path):
    lines = (golden / 'ultrashort_e2e_tracks.jsonl').read_text().splitlines()
    truncated = tmp_path / 'truncated.jsonl'
    truncated.write_text('\n'.join(lines[:500]) + '\n')
    assert compare_jsonl(truncated, golden / 'ultrashort_e2e_tracks.jsonl')

def test_real_golden_matches_itself():
    stats = golden / 'ultrashort_e2e_stats.json'
    tracks = golden / 'ultrashort_e2e_tracks.jsonl'
    assert compare_json(stats, stats) == []
    assert compare_jsonl(tracks, tracks) == []
