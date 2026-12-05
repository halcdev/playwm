import os

import numpy as np
import pytest
import torch

import playwm

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "reference.npz")


@pytest.fixture(scope="session")
def model():
    torch.set_num_threads(min(8, torch.get_num_threads()))
    return playwm.load("cpu")


@pytest.fixture(scope="session")
def ref():
    with np.load(DATA) as z:
        return {k: torch.from_numpy(z[k]) for k in z.files}
