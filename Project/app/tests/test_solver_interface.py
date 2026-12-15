"""Тесты единого интерфейса методов решения EcoFiber."""

import pytest

from src.model.parameters import get_default_parameters
import src.solvers.solver_interface as solver_interface_module
from src.solvers.solver_interface import SolverInterface


def test_interface_exposes_bellman_method():
    interface = SolverInterface()

    assert interface.method == "bellman"
    assert interface.available_methods == ("bellman",)


def test_interface_rejects_unknown_method():
    with pytest.raises(ValueError, match="Неизвестный метод"):
        SolverInterface(method="simplex")


def test_interface_rejects_empty_method():
    with pytest.raises(ValueError, match="название метода"):
        SolverInterface(method=" ")


def test_interface_delegates_to_selected_solver(monkeypatch):
    params = get_default_parameters()
    expected_result = object()
    captured = {}

    class FakeBellmanSolver:
        def __init__(self, received_params, tolerance=None):
            captured["params"] = received_params
            captured["tolerance"] = tolerance

        def solve(self):
            captured["called"] = True
            return expected_result

    monkeypatch.setattr(
        solver_interface_module,
        "BellmanSolver",
        FakeBellmanSolver,
    )
    # Обновляем реестр для этого теста, поскольку он хранит класс решателя.
    monkeypatch.setitem(
        SolverInterface._SOLVERS,
        "bellman",
        FakeBellmanSolver,
    )

    result = SolverInterface(tolerance=1e-6).solve(params)

    assert result is expected_result
    assert captured["params"] is params
    assert captured["tolerance"] == 1e-6
    assert captured["called"] is True


def test_interface_requires_model_parameters():
    with pytest.raises(TypeError, match="ModelParameters"):
        SolverInterface().solve({})
