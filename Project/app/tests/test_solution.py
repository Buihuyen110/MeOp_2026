"""
Интеграционные тесты модели EcoFiber.

Проверяются полный цикл оптимизации Беллмана и сохранение результата.
Запуск из каталога app: pytest -v
"""

import json

import numpy as np
import pytest

from src.model.parameters import get_default_parameters
from src.solvers.bellman import solve_bellman
from src.data_io.output_writer import OutputWriter


@pytest.fixture(scope="module")
def optimization_result():
    """Один раз выполнить полную оптимизацию для всех тестов модуля."""
    params = get_default_parameters()
    return solve_bellman(params)


def test_bellman_returns_optimal_result(optimization_result):
    """Проверить успешное завершение оптимизации."""
    result = optimization_result

    assert result.status == "optimal"
    assert result.total_expected_profit is not None
    assert np.isfinite(result.total_expected_profit)
    assert result.total_expected_profit > 0


def test_bellman_solves_all_weeks(optimization_result):
    """Проверить полноту плана и число решённых LP-задач."""
    result = optimization_result
    params = get_default_parameters()

    assert len(result.production_plan) == params.planning_horizon
    assert [week.week for week in result.production_plan] == list(
        range(1, params.planning_horizon + 1)
    )

    # 12 недель × 61 узел обратного прохода + 12 LP прямого прохода.
    expected_lp_solves = (
        params.planning_horizon * params.grid.number_of_nodes
        + params.planning_horizon
    )
    assert result.total_lp_solves == expected_lp_solves == 744


def test_weekly_solution_values_are_valid(optimization_result):
    """Проверить размерности и ограничения переменных модели."""
    result = optimization_result
    params = get_default_parameters()

    number_of_demand_scenarios = len(params.demand_scenarios)
    number_of_quality_scenarios = len(params.quality_scenarios)
    number_of_products = len(params.products)

    for week_solution in result.production_plan:
        production = np.asarray(week_solution.production, dtype=float)
        sales = np.asarray(week_solution.sales, dtype=float)

        assert production.shape == (number_of_products,)
        assert sales.shape == (
            number_of_demand_scenarios,
            number_of_quality_scenarios,
            number_of_products,
        )

        assert np.all(np.isfinite(production))
        assert np.all(np.isfinite(sales))
        assert np.all(production >= -1e-6)
        assert np.all(sales >= -1e-6)

        assert np.isfinite(week_solution.start_stock)
        assert np.isfinite(week_solution.end_stock)
        assert np.isfinite(week_solution.weekly_profit)
        assert np.isfinite(week_solution.objective_value)
        assert week_solution.overtime_m1 >= -1e-6
        assert week_solution.overtime_m2 >= -1e-6
        assert week_solution.extra_bagasse >= -1e-6
        assert week_solution.overtime_m1 <= params.machines.m1_overtime_max + 1e-6
        assert week_solution.overtime_m2 <= params.machines.m2_overtime_max + 1e-6

        assert week_solution.start_stock >= -1e-6
        assert week_solution.start_stock <= params.grid.max_stock + 1e-6
        assert week_solution.end_stock >= -1e-6

        if week_solution.week < params.planning_horizon:
            assert (
                week_solution.end_stock
                <= params.warehouse.intermediate_stock_limit + 1e-6
            )
        else:
            assert (
                week_solution.end_stock
                <= params.warehouse.max_capacity + 1e-6
            )

        # Для каждой пары (сценарий спроса, сценарий качества)
        # продажи не превышают годный выпуск при данном качестве.
        for ell in range(number_of_quality_scenarios):
            good_production = production * np.asarray(
                [
                    params.good_rate(i, ell)
                    for i in range(number_of_products)
                ],
                dtype=float,
            )
            assert np.all(sales[:, ell, :] <= good_production[None, :] + 1e-5)

        # Годный выпуск должен полностью покрывать спрос во всех девяти комбинациях.
        for k, scenario in enumerate(params.demand_scenarios):
            for ell in range(number_of_quality_scenarios):
                demand = np.asarray(
                    [scenario.coefficient * params.base_demand[week_solution.week - 1][i]
                     for i in range(number_of_products)],
                    dtype=float,
                )
                good_production = production * np.asarray(
                    [params.good_rate(i, ell) for i in range(number_of_products)],
                    dtype=float,
                )
                assert np.all(good_production >= demand - 1e-5)

        # Для каждого сценария спроса продажи не превышают спрос.
        for k, scenario in enumerate(params.demand_scenarios):
            demand = np.asarray(
                [
                    scenario.coefficient
                    * params.base_demand[week_solution.week - 1][i]
                    for i in range(number_of_products)
                ],
                dtype=float,
            )
            assert np.all(sales[k, :, :] <= demand[None, :] + 1e-5)

        # Проверка материального баланса с учётом дополнительной закупки.
        used_bagasse = sum(
            product.bagasse_usage * production[i]
            for i, product in enumerate(params.products)
        )
        expected_end_stock = (
            week_solution.start_stock
            + params.warehouse.weekly_delivery
            + week_solution.extra_bagasse
            - used_bagasse
        )
        assert week_solution.end_stock == pytest.approx(expected_end_stock, abs=1e-5)

        # Проверка ограничения рабочего времени с учётом сверхурочных часов.
        m1_load = sum(product.m1_time * production[i] for i, product in enumerate(params.products))
        m2_load = sum(product.m2_time * production[i] for i, product in enumerate(params.products))
        assert m1_load <= params.machines.m1_capacity + week_solution.overtime_m1 + 1e-5
        assert m2_load <= params.machines.m2_capacity + week_solution.overtime_m2 + 1e-5


def test_expected_profit_matches_weekly_profit_sum(optimization_result):
    """Проверить согласованность общей и недельной ожидаемой прибыли."""
    result = optimization_result

    weekly_profit_sum = sum(
        solution.weekly_profit
        for solution in result.production_plan
    )

    assert result.total_expected_profit == pytest.approx(
        weekly_profit_sum,
        rel=1e-8,
        abs=1e-4,
    )


def test_bellman_value_function_is_available(optimization_result):
    """Проверить наличие функций ценности для всех этапов."""
    result = optimization_result
    params = get_default_parameters()

    assert len(result.value_functions) == params.planning_horizon

    for week in range(1, params.planning_horizon + 1):
        value_function = result.value_functions[week]

        assert len(value_function.grid) == params.grid.number_of_nodes
        assert len(value_function.values) == params.grid.number_of_nodes
        assert np.all(np.isfinite(value_function.grid))
        assert np.all(np.isfinite(value_function.values))


def test_output_writer_creates_valid_json(optimization_result, tmp_path):
    """Проверить сохранение результата в корректный JSON-файл."""
    output_path = tmp_path / "solution.json"
    writer = OutputWriter(output_path)

    saved_path = writer.write_result(optimization_result)

    assert saved_path == output_path
    assert output_path.exists()

    with output_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    assert data["status"] == "optimal"
    assert data["summary"]["total_lp_solves"] == (
        optimization_result.total_lp_solves
    )
    assert data["summary"]["total_additional_bagasse_kg"] == pytest.approx(
        sum(week.extra_bagasse for week in optimization_result.production_plan)
    )
    assert data["scenario_structure"]["sales_array_order"] == [
        "demand_scenario",
        "quality_scenario",
        "product",
    ]
    assert len(data["production_plan"]) == get_default_parameters().planning_horizon == 12
    assert len(data["value_functions"]) == 12

    for week_data in data["production_plan"]:
        sales = np.asarray(week_data["sales_by_scenario"], dtype=float)
        assert sales.shape == (3, 3, 3)
        assert week_data["sales_dimensions"] == [
            "demand_scenario",
            "quality_scenario",
            "product",
        ]
        assert "overtime" in week_data
        assert "additional_bagasse_kg" in week_data
