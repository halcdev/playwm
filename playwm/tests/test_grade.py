"""End to end on the CPU: jepa_dojo's grader runs playwm.policy in its own process with the torch simulator."""
import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("jepa_dojo")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_grade_two_tasks():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([REPO] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    env.setdefault("OMP_NUM_THREADS", "4")
    cmd = [sys.executable, "-m", "jepa_dojo.pusht_pro.grade", "--policy", "playwm.policy", "--policy-arg", '{"N": 16}',
           "--split", "dev", "--tasks", "2", "--sim", "torch", "--device", "cpu"]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    r = json.loads(p.stdout)
    assert r["privileged"] == [], r["privileged"]
    assert r["tasks"] == 2 and r["stopped_early"] is None and r["nonfinite_actions"] == 0
