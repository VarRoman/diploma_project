import os
import subprocess
from pathlib import Path

import pytest

from compare_run import compare_json, compare_jsonl

root = Path(__file__).resolve().parents[1]
golden = root / 'tests' / 'golden'
baseline = root / 'tests' / 'test_baseline'
video = root / 'data' / 'videos' / 'Japan_vs_Poland_ultrashort.mp4'
model = root / 'models' / 'custom' / 'main_model_april.pt'
pipeline = root / 'scripts' / 'pipeline' / 'run_pipeline.sh'
name = 'ultrashort_e2e'

@pytest.mark.e2e
def test_pipeline_reproduces_golden(tmp_path):
    for required in (video, model):
        if not required.exists():
            pytest.skip(f'Path {required.relative_to(root)}')

    env = {**os.environ, 'OUTDIR': str(tmp_path), 'NO_OVERLAY': '1', 'MODEL': str(model)}
    result = subprocess.run(
        ['bash', str(pipeline), str(video), name],
        env=env, capture_output=True, text=True, timeout=900,
    )
    assert result.returncode == 0, result.stderr[-3000:]

    stats_diffs = compare_json(tmp_path / f'{name}_stats.json', golden / f'{name}_stats.json')
    assert not stats_diffs, 'stats:\n' + '\n'.join(stats_diffs[:20])

    tracks_diffs = compare_jsonl(tmp_path / f'{name}_tracks.jsonl', golden / f'{name}_tracks.jsonl')
    assert not tracks_diffs, 'tracks:\n' + '\n'.join(tracks_diffs[:20])

