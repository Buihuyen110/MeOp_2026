"""Модульные тесты решателя Simplex."""

import pytest
from src.solvers.simplex import solve_lp


def test_simplex_solves_bounded_maximization_problem():
    result = solve_lp(c=[3, 2], A=[[1, 1], [1, 0], [0, 1]], b=[4, 2, 3])
    assert result.status == "optimal"
    assert result.x[0] == pytest.approx(2.0, abs=1e-6)
    assert result.x[1] == pytest.approx(2.0, abs=1e-6)
    assert result.objective_value == pytest.approx(10.0, abs=1e-6)


def test_simplex_supports_equality_constraints():
    result = solve_lp(
        c=[1, 1], A=[[1, 1], [1, 0], [0, 1]], b=[4, 3, 3],
        senses=["=", "<=", "<="],
    )
    assert result.status == "optimal"
    assert result.objective_value == pytest.approx(4.0, abs=1e-6)


def test_simplex_detects_infeasible_problem():
    result = solve_lp(c=[1], A=[[1], [1]], b=[1, 2], senses=["<=", ">="])
    assert result.status == "infeasible"


def test_simplex_detects_unbounded_problem():
    result = solve_lp(c=[1], A=[], b=[])
    assert result.status == "unbounded"
