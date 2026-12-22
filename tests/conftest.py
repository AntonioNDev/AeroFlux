import pytest

from formulas.mesh import MeshModel
from formulas.pipeline import TestSettings as Settings, run_test
from formulas.prescribed_solver import PrescribedCpSolver

@pytest.fixture(scope="module")
def preview():
    # Real pipeline result
    return run_test(PrescribedCpSolver(), MeshModel.demo(), Settings(altitude=10000), lambda *_: None)
