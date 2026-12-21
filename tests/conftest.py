import matplotlib

matplotlib.use("Agg")  # no windows during tests

import matplotlib.pyplot as plt
import pytest

import helpers


@pytest.fixture(scope="session")
def lv():
    return helpers.lotka_volterra()


@pytest.fixture(scope="session")
def rot():
    return helpers.rotation()


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")
