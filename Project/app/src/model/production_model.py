"""Формирование недельных LP-задач модели EcoFiber."""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from model.parameters import ModelParameters


@dataclass
class WeeklyVariableLayout:
    """Индексы переменных недельной задачи линейного программирования."""

    x_start: int
    y_start: int
    stock_index: int
    overtime_m1_index: int
    overtime_m2_index: int
    extra_bagasse_index: int
    continuation_index: Optional[int]
    number_of_variables: int
    number_of_products: int
    number_of_demand_scenarios: int
    number_of_quality_scenarios: int

    @property
    def number_of_scenarios(self) -> int:
        return self.number_of_demand_scenarios * self.number_of_quality_scenarios


@dataclass
class WeeklyLPProblem:
    """LP-задача для одной недели."""

    c: np.ndarray
    A: List[List[float]]
    b: List[float]
    senses: List[str]
    layout: WeeklyVariableLayout


class ProductionModel:
    """Математическая модель производственного планирования."""

    def __init__(self, params: ModelParameters, feasibility_tolerance: float = 1e-6):
        self.params = params
        self.feasibility_tolerance = feasibility_tolerance

    def build_weekly_problem(
        self,
        week: int,
        start_stock: float,
        continuation_segments=None,
        tolerance: float = 1e-7,
    ) -> WeeklyLPProblem:
        """Построить недельную LP-задачу для заданного состояния склада."""
        if not 1 <= week <= self.params.planning_horizon:
            raise ValueError("Недопустимый номер недели.")

        warehouse = self.params.warehouse
        if start_stock < -tolerance:
            raise ValueError("Начальный запас не может быть отрицательным.")
        if start_stock > self.params.grid.max_stock + tolerance:
            raise ValueError("Начальный запас выходит за пределы сетки состояний.")

        available_stock = start_stock + warehouse.weekly_delivery
        if available_stock > warehouse.max_capacity + tolerance:
            raise ValueError("Запас после регулярной поставки превышает вместимость склада.")

        products = self.params.products
        demand_scenarios = self.params.demand_scenarios
        quality_scenarios = self.params.quality_scenarios
        number_of_products = len(products)
        number_of_demand_scenarios = len(demand_scenarios)
        number_of_quality_scenarios = len(quality_scenarios)

        if (number_of_products, number_of_demand_scenarios, number_of_quality_scenarios) != (3, 3, 3):
            raise ValueError(
                "Текущая реализация рассчитана на 3 продукта, "
                "3 сценария спроса и 3 сценария качества."
            )

        number_of_combinations = number_of_demand_scenarios * number_of_quality_scenarios
        x_start = 0
        y_start = number_of_products
        stock_index = y_start + number_of_products * number_of_combinations
        overtime_m1_index = stock_index + 1
        overtime_m2_index = stock_index + 2
        extra_bagasse_index = stock_index + 3
        has_continuation = continuation_segments is not None
        continuation_index = extra_bagasse_index + 1 if has_continuation else None
        number_of_variables = extra_bagasse_index + 1 + int(has_continuation)

        layout = WeeklyVariableLayout(
            x_start=x_start,
            y_start=y_start,
            stock_index=stock_index,
            overtime_m1_index=overtime_m1_index,
            overtime_m2_index=overtime_m2_index,
            extra_bagasse_index=extra_bagasse_index,
            continuation_index=continuation_index,
            number_of_variables=number_of_variables,
            number_of_products=number_of_products,
            number_of_demand_scenarios=number_of_demand_scenarios,
            number_of_quality_scenarios=number_of_quality_scenarios,
        )

        c = np.zeros(number_of_variables, dtype=float)
        for i, product in enumerate(products):
            c[x_start + i] = -product.production_cost

        for k in range(number_of_demand_scenarios):
            for ell in range(number_of_quality_scenarios):
                probability = self.params.joint_probability(k, ell)
                combination_index = k * number_of_quality_scenarios + ell
                for i, product in enumerate(products):
                    y_index = y_start + combination_index * number_of_products + i
                    c[y_index] = probability * product.price

        machines = self.params.machines
        c[overtime_m1_index] = -machines.m1_overtime_cost
        c[overtime_m2_index] = -machines.m2_overtime_cost
        c[extra_bagasse_index] = -self.params.procurement.additional_bagasse_cost
        if has_continuation:
            c[continuation_index] = 1.0

        A: List[List[float]] = []
        b: List[float] = []
        senses: List[str] = []

        def add_constraint(coefficients: np.ndarray, rhs: float, sense: str = "<=") -> None:
            A.append(coefficients.tolist())
            b.append(float(rhs))
            senses.append(sense)

        # Ограничения загрузки оборудования с учётом сверхурочных часов.
        machine_1 = np.zeros(number_of_variables)
        machine_2 = np.zeros(number_of_variables)
        for i, product in enumerate(products):
            machine_1[x_start + i] = product.m1_time
            machine_2[x_start + i] = product.m2_time
        machine_1[overtime_m1_index] = -1.0
        machine_2[overtime_m2_index] = -1.0
        add_constraint(machine_1, machines.m1_capacity)
        add_constraint(machine_2, machines.m2_capacity)

        overtime_m1_limit = np.zeros(number_of_variables)
        overtime_m1_limit[overtime_m1_index] = 1.0
        add_constraint(overtime_m1_limit, machines.m1_overtime_max)
        overtime_m2_limit = np.zeros(number_of_variables)
        overtime_m2_limit[overtime_m2_index] = 1.0
        add_constraint(overtime_m2_limit, machines.m2_overtime_max)

        # Баланс сырья: R = S + A + e - суммарный расход.
        material_balance = np.zeros(number_of_variables)
        for i, product in enumerate(products):
            material_balance[x_start + i] = product.bagasse_usage
        material_balance[stock_index] = 1.0
        material_balance[extra_bagasse_index] = -1.0
        add_constraint(material_balance, available_stock, "=")

        # Ограничение конечного остатка на складе.
        end_stock_limit = (
            warehouse.intermediate_stock_limit
            if week < self.params.planning_horizon
            else warehouse.max_capacity
        )
        stock_limit = np.zeros(number_of_variables)
        stock_limit[stock_index] = 1.0
        add_constraint(stock_limit, end_stock_limit)

        # Продажи и отсутствие дефицита для всех девяти комбинаций сценариев.
        for k, demand_scenario in enumerate(demand_scenarios):
            for ell in range(number_of_quality_scenarios):
                combination_index = k * number_of_quality_scenarios + ell
                for i in range(number_of_products):
                    y_index = y_start + combination_index * number_of_products + i
                    demand = demand_scenario.coefficient * self.params.base_demand[week - 1][i]
                    good_rate = self.params.good_rate(i, ell)

                    sales_capacity = np.zeros(number_of_variables)
                    sales_capacity[y_index] = 1.0
                    sales_capacity[x_start + i] = -good_rate
                    add_constraint(sales_capacity, 0.0)

                    sales_demand = np.zeros(number_of_variables)
                    sales_demand[y_index] = 1.0
                    add_constraint(sales_demand, demand)

                    # Годный выпуск обязан покрывать спрос при каждой паре сценариев.
                    demand_coverage = np.zeros(number_of_variables)
                    demand_coverage[x_start + i] = -good_rate
                    add_constraint(demand_coverage, -demand)

        # Ограничения кусочно-линейной будущей ценности.
        if has_continuation:
            alpha_values, beta_values = continuation_segments
            for alpha, beta in zip(alpha_values, beta_values):
                continuation_constraint = np.zeros(number_of_variables)
                continuation_constraint[continuation_index] = 1.0
                continuation_constraint[stock_index] = -beta
                add_constraint(continuation_constraint, alpha)

        return WeeklyLPProblem(c, A, b, senses, layout)

    def check_feasibility(self, week: int, problem: WeeklyLPProblem, solution: np.ndarray) -> None:
        """Проверить выполнение всех ограничений найденного решения."""
        A_arr = np.asarray(problem.A, dtype=float)
        b_arr = np.asarray(problem.b, dtype=float)
        residual = A_arr @ solution - b_arr
        scale = 1.0 + np.abs(b_arr) + np.abs(A_arr) @ np.abs(solution)
        allowed = self.feasibility_tolerance * scale

        for i, sense in enumerate(problem.senses):
            if sense == "<=":
                excess = residual[i] - allowed[i]
            elif sense == ">=":
                excess = -residual[i] - allowed[i]
            else:
                excess = abs(residual[i]) - allowed[i]
            if excess > 0.0:
                raise RuntimeError(
                    f"Неделя {week}: решение LP нарушает ограничение {i} "
                    f"(невязка {residual[i]:.6g})."
                )

        if np.min(solution) < -self.feasibility_tolerance:
            raise RuntimeError(f"Неделя {week}: решение LP содержит отрицательную переменную.")

    def calculate_weekly_profit(
        self,
        production: np.ndarray,
        sales: np.ndarray,
        overtime_m1: float = 0.0,
        overtime_m2: float = 0.0,
        extra_bagasse: float = 0.0,
    ) -> float:
        """Рассчитать ожидаемую прибыль с учётом всех дополнительных затрат."""
        expected_revenue = 0.0
        for k in range(len(self.params.demand_scenarios)):
            for ell in range(len(self.params.quality_scenarios)):
                probability = self.params.joint_probability(k, ell)
                for i, product in enumerate(self.params.products):
                    expected_revenue += probability * product.price * sales[k, ell, i]

        production_cost = sum(
            product.production_cost * production[i]
            for i, product in enumerate(self.params.products)
        )
        machine_cost = (
            self.params.machines.m1_overtime_cost * overtime_m1
            + self.params.machines.m2_overtime_cost * overtime_m2
        )
        procurement_cost = self.params.procurement.additional_bagasse_cost * extra_bagasse
        return float(expected_revenue - production_cost - machine_cost - procurement_cost)
