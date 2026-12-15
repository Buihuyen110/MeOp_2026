"""Проверка входных параметров модели EcoFiber."""

from math import isclose, isfinite

from .parameters import ModelParameters


def validate_parameters(params: ModelParameters) -> None:
    """Проверить полноту, типы и согласованность параметров модели."""
    if not isinstance(params, ModelParameters):
        raise TypeError("params must be a ModelParameters object.")
    print("Actual class:", type(params))
    print("Expected class:", ModelParameters)
    print("Actual module:", type(params).__module__)
    print("Expected module:", ModelParameters.__module__)
    print("Same class:", type(params) is ModelParameters)


    if params.planning_horizon <= 0:
        raise ValueError("Planning horizon must be positive.")
    if len(params.base_demand) != params.planning_horizon:
        raise ValueError("The number of demand rows must equal the planning horizon.")

    if len(params.products) != 3:
        raise ValueError("The model requires exactly three products.")
    for product in params.products:
        values = (
            product.price, product.production_cost, product.good_rate,
            product.bagasse_usage, product.m1_time, product.m2_time,
        )
        if not all(isfinite(value) for value in values):
            raise ValueError(f"Product parameters of {product.name} must be finite.")
        if product.price <= 0:
            raise ValueError(f"Price of {product.name} must be positive.")
        if product.production_cost < 0:
            raise ValueError(f"Production cost of {product.name} cannot be negative.")
        if not 0 < product.good_rate <= 1:
            raise ValueError(f"Good rate of {product.name} must be in (0, 1].")
        if product.bagasse_usage <= 0:
            raise ValueError(f"Bagasse usage of {product.name} must be positive.")
        if product.m1_time <= 0 or product.m2_time <= 0:
            raise ValueError(f"Machine processing times of {product.name} must be positive.")

    for week, demand_row in enumerate(params.base_demand, start=1):
        if len(demand_row) != len(params.products):
            raise ValueError(
                f"Week {week}: demand data must contain {len(params.products)} product values."
            )
        if any(not isfinite(value) or value < 0 for value in demand_row):
            raise ValueError(f"Week {week}: demand must be finite and non-negative.")

    if len(params.demand_scenarios) != 3:
        raise ValueError("The model requires exactly three demand scenarios.")
    for scenario in params.demand_scenarios:
        if not isfinite(scenario.coefficient) or scenario.coefficient <= 0:
            raise ValueError(f"Scenario coefficient of {scenario.name} must be positive and finite.")
        if not isfinite(scenario.probability) or scenario.probability < 0:
            raise ValueError(f"Probability of demand scenario {scenario.name} cannot be negative.")
    demand_probability = sum(item.probability for item in params.demand_scenarios)
    if not isclose(demand_probability, 1.0, abs_tol=1e-9):
        raise ValueError("Demand scenario probabilities must sum to 1.")

    if len(params.quality_scenarios) != 3:
        raise ValueError("The model requires exactly three quality scenarios.")
    for scenario_index, scenario in enumerate(params.quality_scenarios):
        if not isfinite(scenario.defect_adjustment):
            raise ValueError(f"Quality adjustment of {scenario.name} must be finite.")
        if not isfinite(scenario.probability) or scenario.probability < 0:
            raise ValueError(f"Probability of quality scenario {scenario.name} cannot be negative.")
        for product_index, product in enumerate(params.products):
            good_rate = params.good_rate(product_index, scenario_index)
            if not 0 < good_rate <= 1:
                raise ValueError(
                    f"Good-product share for {product.name} under {scenario.name} must be in (0, 1]."
                )
    quality_probability = sum(item.probability for item in params.quality_scenarios)
    if not isclose(quality_probability, 1.0, abs_tol=1e-9):
        raise ValueError("Quality scenario probabilities must sum to 1.")

    joint_probability = sum(
        demand.probability * quality.probability
        for demand in params.demand_scenarios
        for quality in params.quality_scenarios
    )
    if not isclose(joint_probability, 1.0, abs_tol=1e-9):
        raise ValueError("Joint probabilities of the nine combinations must sum to 1.")

    warehouse = params.warehouse
    warehouse_values = (
        warehouse.initial_stock, warehouse.weekly_delivery,
        warehouse.max_capacity, warehouse.intermediate_stock_limit,
    )
    if not all(isfinite(value) for value in warehouse_values):
        raise ValueError("Warehouse parameters must be finite.")
    if warehouse.initial_stock < 0 or warehouse.weekly_delivery < 0:
        raise ValueError("Initial stock and weekly delivery cannot be negative.")
    if warehouse.max_capacity <= 0:
        raise ValueError("Warehouse capacity must be positive.")
    if warehouse.intermediate_stock_limit < 0:
        raise ValueError("Intermediate stock limit cannot be negative.")
    if warehouse.initial_stock > warehouse.max_capacity:
        raise ValueError("Initial stock cannot exceed warehouse capacity.")
    if warehouse.intermediate_stock_limit > warehouse.max_capacity:
        raise ValueError("Intermediate stock limit cannot exceed warehouse capacity.")

    machines = params.machines
    machine_values = (
        machines.m1_capacity, machines.m2_capacity,
        machines.m1_overtime_max, machines.m2_overtime_max,
        machines.m1_overtime_cost, machines.m2_overtime_cost,
    )
    if not all(isfinite(value) for value in machine_values):
        raise ValueError("Machine parameters must be finite.")
    if machines.m1_capacity <= 0 or machines.m2_capacity <= 0:
        raise ValueError("Machine capacities must be positive.")
    if min(machines.m1_overtime_max, machines.m2_overtime_max) < 0:
        raise ValueError("Maximum overtime hours cannot be negative.")
    if min(machines.m1_overtime_cost, machines.m2_overtime_cost) < 0:
        raise ValueError("Overtime costs cannot be negative.")

    if not isfinite(params.procurement.additional_bagasse_cost) or params.procurement.additional_bagasse_cost < 0:
        raise ValueError("Additional bagasse cost must be finite and non-negative.")

    grid = params.grid
    if not all(isfinite(value) for value in (grid.min_stock, grid.max_stock, grid.step)):
        raise ValueError("Bellman grid parameters must be finite.")
    if grid.step <= 0:
        raise ValueError("Grid step must be positive.")
    if grid.max_stock <= grid.min_stock:
        raise ValueError("Grid maximum stock must be greater than minimum stock.")
    if not isclose(
        (grid.max_stock - grid.min_stock) / grid.step,
        round((grid.max_stock - grid.min_stock) / grid.step),
        abs_tol=1e-9,
    ):
        raise ValueError("Grid step must divide the stock interval exactly.")
    if not isclose(grid.min_stock, 0.0, abs_tol=1e-9):
        raise ValueError("The current model requires the Bellman grid to start at 0 kg.")
    if not isclose(grid.max_stock, warehouse.intermediate_stock_limit, abs_tol=1e-9):
        raise ValueError("Bellman grid maximum must equal the intermediate stock limit.")
