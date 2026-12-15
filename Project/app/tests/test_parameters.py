"""Тесты структуры и значений параметров модели EcoFiber."""

from math import isclose

from src.model.parameters import get_default_parameters
from src.data_io.input_reader import load_parameters


def test_default_parameters_have_expected_structure():
    params = get_default_parameters()

    assert params.planning_horizon == 12
    assert len(params.products) == 3
    assert len(params.demand_scenarios) == 3
    assert len(params.quality_scenarios) == 3
    assert len(params.base_demand) == params.planning_horizon
    assert all(len(row) == len(params.products) for row in params.base_demand)


def test_demand_and_quality_probabilities_are_normalized():
    params = get_default_parameters()

    assert isclose(
        sum(s.probability for s in params.demand_scenarios), 1.0,
        abs_tol=1e-9,
    )
    assert isclose(
        sum(s.probability for s in params.quality_scenarios), 1.0,
        abs_tol=1e-9,
    )

    joint_probabilities = [
        params.joint_probability(k, ell)
        for k in range(len(params.demand_scenarios))
        for ell in range(len(params.quality_scenarios))
    ]
    assert len(joint_probabilities) == 9
    assert isclose(sum(joint_probabilities), 1.0, abs_tol=1e-9)


def test_quality_scenarios_change_good_product_share():
    params = get_default_parameters()

    for product_index, product in enumerate(params.products):
        good_rates = [
            params.good_rate(product_index, ell)
            for ell in range(len(params.quality_scenarios))
        ]

        assert good_rates[0] > good_rates[1] > good_rates[2]
        assert good_rates[1] == product.good_rate
        assert all(0 < rate <= 1 for rate in good_rates)


def test_bellman_grid_has_expected_number_of_nodes():
    params = get_default_parameters()
    nodes = params.grid.get_nodes()

    assert len(nodes) == params.grid.number_of_nodes
    assert params.grid.number_of_nodes == 61
    assert nodes[0] == params.grid.min_stock
    assert nodes[-1] == params.grid.max_stock


def test_additional_resource_parameters_are_loaded():
    params = get_default_parameters()

    assert params.machines.m1_overtime_max == 7.0
    assert params.machines.m2_overtime_max == 7.0
    assert params.machines.m1_overtime_cost == 23000.0
    assert params.machines.m2_overtime_cost == 19000.0
    assert params.procurement.additional_bagasse_cost == 1400.0


def test_json_configuration_contains_option2_resource_parameters():
    params = load_parameters()

    assert params.machines.m1_overtime_max == 7.0
    assert params.machines.m2_overtime_max == 7.0
    assert params.procurement.additional_bagasse_cost == 1400.0
