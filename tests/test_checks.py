"""Runs the check scripts; each one raises if a check fails."""
import os, pathlib, subprocess, sys
import pytest
HERE = pathlib.Path(__file__).parent

@pytest.mark.parametrize("name", sorted(p.name for p in HERE.glob("check_*.py")))
def test_check(name, tmp_path):
    r = subprocess.run([sys.executable, str(HERE / name)], cwd=tmp_path, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(HERE.parent)})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
