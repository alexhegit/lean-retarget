"""Fixtures of the tracking tests."""

import pytest

from leanretarget.physics_retarget.tracking.method_options import reward_contract_from_options
from leanretarget.physics_retarget.tracking.terms.reward import REWARD_WEIGHT_NAMES
from tests.fixtures.rl_tracking_config import resolved_options
from tests.fixtures.sampling_task import make_sampling_task


@pytest.fixture
def native_reward_weights():
    reward = reward_contract_from_options(resolved_options()["task"]["reward"])
    return {name: float(reward[name]) for name in REWARD_WEIGHT_NAMES}


@pytest.fixture
def sampling_task(monkeypatch):
    return make_sampling_task(monkeypatch)
