import numpy as np
import pytest

from little_vk import Ctx


@pytest.fixture(scope="session")
def ctx():
    c = Ctx()
    yield c
    c.close()


@pytest.fixture
def rng():
    return np.random.default_rng(20261021)
