import pytest

from formulas.mesh import MeshModel
from formulas.pipeline import TestSettings as Settings, run_test
from formulas.placeholder import PlaceholderSolver

@pytest.fixture(scope="module")
def preview():
    # Real pipeline result
    return run_test(PlaceholderSolver(), MeshModel.demo(), Settings(altitude=10000), lambda *_: None)
