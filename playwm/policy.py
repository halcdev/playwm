"""PlayWM as a jepa_dojo Push-T Pro method.

    python -m jepa_dojo.pusht_pro.grade --policy playwm.policy --split test
    python -m jepa_dojo.pusht_pro.grade --policy playwm.policy --policy-arg '{"seed": "bed2b", "N": 256}' --split dev

--policy-arg is JSON (or a path to a JSON file) with optional keys: seed (the planner's noise seed, default "bed2";
"bed2" and "bed2b" are the two planner seeds behind the reported results), N (candidates per replan, 1024),
task_chunk (50), weights_dir (the packaged weights).
"""
from __future__ import annotations

import json
import os
import sys

from . import load

DEFAULTS = {"seed": "bed2", "N": 1024, "task_chunk": 50, "weights_dir": None}


def parse_arg(arg):
    if arg is None:
        a = {}
    elif isinstance(arg, dict):
        a = arg
    elif os.path.isfile(arg):
        with open(arg) as f:
            a = json.load(f)
    else:
        a = json.loads(arg)
    unknown = set(a) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown policy-arg keys {sorted(unknown)}; known: {sorted(DEFAULTS)}")
    return {**DEFAULTS, **a}


def make_policy(n_envs, device, arg=None):
    a = parse_arg(arg)
    model = load(device, a["weights_dir"])
    pol = model.planner(n_envs, N=int(a["N"]), sigma=0.3, horizon=10, exec_steps=10, seed=str(a["seed"]),
                        task_chunk=int(a["task_chunk"]))
    print(json.dumps({"playwm_policy": {**a, "sigma": 0.3, "horizon": 10, "exec_steps": 10}}), file=sys.stderr,
          flush=True)
    return pol
