from __future__ import annotations

import pytest

from phenostress.contracts.models import StudyConfig
from phenostress.data.synthetic import SyntheticSpec, generate_synthetic_dataset


@pytest.fixture
def default_synthetic_config() -> StudyConfig:
    return StudyConfig(data_mode="synthetic", seed=7)


@pytest.fixture
def small_synthetic_bundle():
    spec = SyntheticSpec(scenario_name="small", n_participants=10, n_days=48, seed=7)
    return generate_synthetic_dataset(spec)
