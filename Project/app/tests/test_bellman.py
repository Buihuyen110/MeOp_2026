"""Интеграционные тесты алгоритма Беллмана для модели EcoFiber."""

import pytest
import numpy as np

from src.model.parameters import get_default_parameters
from src.model.validation import validate_parameters
from src.solvers.bellman import BellmanSolver
from src.model.production_model import ProductionModel


@pytest.fixture(scope="module")
def bellman_result():
    params = get_default_parameters()
    validate_parameters(params)
    return params, BellmanSolver(params).solve()


def test_bellman_finishes_with_optimal_status(bellman_result):
    _, result = bellman_result
    assert result.status == "optimal"


def test_bellman_recovers_production_plan_for_all_weeks(bellman_result):
    params, result = bellman_result

    assert len(result.production_plan) == params.planning_horizon
    assert [item.week for item in result.production_plan] == list(
        range(1, params.planning_horizon + 1)
    )


def test_bellman_uses_expected_number_of_lp_solves(bellman_result):
    params, result = bellman_result

    # Обратный проход: 12 × 61 LP; прямой проход: ещё 12 LP.
    expected_calls = (
        params.planning_horizon * params.grid.number_of_nodes
        + params.planning_horizon
    )
    assert expected_calls == 744
    assert result.total_lp_solves == expected_calls


def test_weekly_objective_equals_profit_plus_continuation_value(bellman_result):
    _, result = bellman_result

    for solution in result.production_plan:
        assert solution.objective_value == pytest.approx(
            solution.weekly_profit + solution.continuation_value,
            rel=1e-7,
            abs=1e-4,
        )


def test_weekly_sales_have_nine_joint_scenario_combinations(bellman_result):
    params, result = bellman_result

    for solution in result.production_plan:
        assert solution.sales.shape == (
            len(params.demand_scenarios),
            len(params.quality_scenarios),
            len(params.products),
        )


def test_weekly_lp_variable_count_matches_updated_model():
    params = get_default_parameters()
    model = ProductionModel(params)
    continuation = (np.zeros(60), np.zeros(60))

    regular_week = model.build_weekly_problem(
        week=1,
        start_stock=600.0,
        continuation_segments=continuation,
    )
    final_week = model.build_weekly_problem(
        week=12,
        start_stock=600.0,
        continuation_segments=None,
    )

    assert regular_week.layout.number_of_variables == 35
    assert final_week.layout.number_of_variables == 34
    assert regular_week.layout.continuation_index is not None
    assert regular_week.layout.extra_bagasse_index < regular_week.layout.continuation_index
