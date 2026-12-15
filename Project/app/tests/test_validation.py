"""Тесты проверки входных параметров модели EcoFiber."""

from dataclasses import replace

import pytest

from src.model.parameters import get_default_parameters
from src.model.validation import validate_parameters


def test_default_parameters_are_valid():
    validate_parameters(get_default_parameters())


def test_validation_rejects_non_positive_planning_horizon():
    params = get_default_parameters()
    invalid_params = replace(params, planning_horizon=0)

    with pytest.raises((TypeError, ValueError)):
        validate_parameters(invalid_params)


def test_validation_rejects_invalid_demand_probabilities():
    params = get_default_parameters()
    invalid_scenarios = (
        replace(params.demand_scenarios[0], probability=0.5),
        *params.demand_scenarios[1:],
    )
    invalid_params = replace(params, demand_scenarios=invalid_scenarios)

    with pytest.raises(ValueError, match="Demand scenario probabilities"):
        validate_parameters(invalid_params)


def test_validation_rejects_invalid_quality_probabilities():
    params = get_default_parameters()
    invalid_scenarios = (
        replace(params.quality_scenarios[0], probability=0.5),
        *params.quality_scenarios[1:],
    )
    invalid_params = replace(params, quality_scenarios=invalid_scenarios)

    with pytest.raises(ValueError, match="Quality scenario probabilities"):
        validate_parameters(invalid_params)


def test_validation_rejects_quality_scenario_with_invalid_good_rate():
    params = get_default_parameters()
    # Для EcoBox базовая доля годной продукции равна 0.95.
    # Увеличение брака на 1.0 делает долю годной продукции отрицательной.
    invalid_scenarios = (
        replace(params.quality_scenarios[0], defect_adjustment=1.0),
        *params.quality_scenarios[1:],
    )
    invalid_params = replace(params, quality_scenarios=invalid_scenarios)

    with pytest.raises(ValueError, match="Good-product share"):
        validate_parameters(invalid_params)


def test_validation_rejects_negative_overtime_cost():
    params = get_default_parameters()
    invalid_machines = replace(params.machines, m1_overtime_cost=-1.0)
    invalid_params = replace(params, machines=invalid_machines)

    with pytest.raises(ValueError, match="Overtime costs"):
        validate_parameters(invalid_params)


def test_validation_rejects_negative_additional_bagasse_cost():
    params = get_default_parameters()
    invalid_procurement = replace(params.procurement, additional_bagasse_cost=-1.0)
    invalid_params = replace(params, procurement=invalid_procurement)

    with pytest.raises(ValueError, match="Additional bagasse cost"):
        validate_parameters(invalid_params)
