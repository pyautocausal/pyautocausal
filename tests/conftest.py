import importlib.util
from pathlib import Path
import pandas as pd
import pytest

from pyautocausal.datasets import mpdta


def _load_mock_data_generator():
    module_path = Path(__file__).parent / "utils" / "mock_data.py"
    spec = importlib.util.spec_from_file_location("_pyautocausal_test_mock_data", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_mock_data


_GENERATE_MOCK_DATA = _load_mock_data_generator()


@pytest.fixture
def generate_mock_data():
    """Return the synthetic panel/cross-sectional test dataset generator."""
    return _GENERATE_MOCK_DATA


@pytest.fixture
def lalonde_data():
    """Returns the lalonde fixture dataset for integration tests."""
    fixture_path = Path(__file__).parent / "fixtures" / "lalonde.csv"
    return pd.read_csv(fixture_path)


@pytest.fixture
def minimum_wage_data():
    """Returns a fresh copy of the bundled mpdta dataset for integration tests."""
    return mpdta.copy(deep=True)


@pytest.fixture
def output_dir(tmp_path):
    """Creates a temporary output directory for tests."""
    out = tmp_path / "test_output"
    out.mkdir(exist_ok=True)
    return str(out)
