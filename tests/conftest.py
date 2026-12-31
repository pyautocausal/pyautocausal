from pathlib import Path
import pandas as pd
import pytest

from pyautocausal.datasets import mpdta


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
