
"""
bellman.py

Динамическое программирование Беллмана
для оптимизации производственной программы EcoFiber.

Недельные задачи линейного программирования
решаются двухфазным симплекс-методом.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from ..model.parameters import ModelParameters
from solvers.simplex import solve_lp
from model.production_model import ProductionModel

# Структуры результатов
@dataclass
class PiecewiseLinearValue:
    """Кусочно-линейная функция ценности."""

    grid: np.ndarray
    values: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray


@dataclass
class WeeklySolution:
    """Результат решения недельной задачи."""

    week: int
    start_stock: float
    production: np.ndarray
    sales: np.ndarray
    end_stock: float
    overtime_m1: float
    overtime_m2: float
    extra_bagasse: float
    continuation_value: float
    weekly_profit: float
    objective_value: float
    simplex_iterations: int


@dataclass
class BellmanResult:
    """Итоговый результат динамического программирования."""

    status: str
    value_functions: Dict[int, PiecewiseLinearValue]
    production_plan: List[WeeklySolution]
    total_expected_profit: Optional[float]
    total_lp_solves: int
    # V1(S0) по сетке и разница «восстановленный план − V1(S0)» (>= 0).
    grid_start_value: Optional[float] = None
    approximation_gap: Optional[float] = None


# Решатель Беллмана
class BellmanSolver:
    """Решатель производственной задачи методом Беллмана."""

    def __init__(
        self,
        params: ModelParameters,
        tolerance: float = 1e-7,
        concavity_tolerance: float = 1e-5,
        max_simplex_iterations: int = 10000,
        consistency_tolerance: float = 1e-3,
        feasibility_tolerance: float = 1e-6,
    ):
        self.params = params
        self.production_model = ProductionModel(
            params,
            feasibility_tolerance=feasibility_tolerance,
        )
        self.tolerance = tolerance
        self.concavity_tolerance = concavity_tolerance
        self.max_simplex_iterations = max_simplex_iterations
        self.consistency_tolerance = consistency_tolerance
        self.feasibility_tolerance = feasibility_tolerance

        self.grid = np.asarray(
            params.grid.get_nodes(),
            dtype=float,
        )

        self.value_functions: Dict[
            int, PiecewiseLinearValue
        ] = {}

        self.total_lp_solves = 0

        # Разности «LP при фактическом запасе − значение по сетке»
        # для каждой недели прямого прохода (заполняется в forward_pass).
        self.weekly_gaps: List[float] = []

    def _tolerance_for(self, value: float) -> float:
        """Допуск сравнения: абсолютная часть + относительная часть."""

        return self.consistency_tolerance + 1e-9 * abs(value)

    def _sum_tolerance(self, weeks: int, value: float) -> float:
        """Допуск для суммы разностей по нескольким неделям."""

        return weeks * self._tolerance_for(value)

    # Построение недельной задачи LP
    def _solve_week(
        self,
        week: int,
        start_stock: float,
        next_value: Optional[PiecewiseLinearValue],
    ) -> WeeklySolution:
        """Построить и решить LP-задачу для одной недели."""


        """Построить и решить LP-задачу для одной недели."""

        continuation_segments = None

        if next_value is not None:
            continuation_segments = (
                next_value.alpha,
                next_value.beta,
            )

        problem = self.production_model.build_weekly_problem(
            week=week,
            start_stock=start_stock,
            continuation_segments=continuation_segments,
            tolerance=self.tolerance,
        )

        result = solve_lp(
            c=problem.c,
            A=problem.A,
            b=problem.b,
            senses=problem.senses,
            tolerance=self.tolerance,
            max_iterations=self.max_simplex_iterations,
        )

        self.total_lp_solves += 1

        if result.status != "optimal":
            raise RuntimeError(
                f"Неделя {week}: LP-задача не решена. "
                f"Статус: {result.status}"
            )

        solution = result.x

        self.production_model.check_feasibility(
            week,
            problem,
            solution,
        )

        layout = problem.layout

        production = solution[
            layout.x_start:
            layout.x_start + layout.number_of_products
        ].copy()

        sales = solution[
            layout.y_start:
            layout.y_start
            + layout.number_of_products * layout.number_of_scenarios
        ].reshape(
            layout.number_of_demand_scenarios,
            layout.number_of_quality_scenarios,
            layout.number_of_products,
        ).copy()

        end_stock = float(solution[layout.stock_index])

        if next_value is not None:
            continuation_value = float(solution[layout.continuation_index])

            interpolated_value = self._interpolate_value(
                next_value,
                end_stock,
            )

            continuation_difference = (
                continuation_value - interpolated_value
            )

            if abs(continuation_difference) > 1e-3:
                print(
                    f"\nОшибка продолжения, неделя {week}:"
                )
                print("Конечный запас:", end_stock)
                print("Значение z в LP:", continuation_value)
                print("Интерполированное значение:", interpolated_value)
                print("Разница:", continuation_difference)

        else:
            continuation_value = 0.0

        overtime_m1 = float(solution[layout.overtime_m1_index])
        overtime_m2 = float(solution[layout.overtime_m2_index])
        extra_bagasse = float(solution[layout.extra_bagasse_index])

        weekly_profit = self.production_model.calculate_weekly_profit(
            production,
            sales,
            overtime_m1=overtime_m1,
            overtime_m2=overtime_m2,
            extra_bagasse=extra_bagasse,
        )

        return WeeklySolution(
            week=week,
            start_stock=float(start_stock),
            production=production,
            sales=sales,
            end_stock=end_stock,
            overtime_m1=overtime_m1,
            overtime_m2=overtime_m2,
            extra_bagasse=extra_bagasse,
            continuation_value=continuation_value,
            weekly_profit=weekly_profit,
            objective_value=float(result.objective_value),
            simplex_iterations=result.iterations,
        )

    
    # Построение кусочно-линейной функции ценности
    def _build_value_function(
        self,
        values: np.ndarray,
    ) -> PiecewiseLinearValue:
        """Построить линейные участки функции ценности."""

        if len(values) != len(self.grid):
            raise ValueError(
                "Количество значений не совпадает с размером сетки."
            )

        slopes = np.diff(values) / np.diff(self.grid)

        intercepts = (
            values[:-1] - slopes * self.grid[:-1]
        )

        # Проверка вогнутости функции ценности.

        for i in range(len(slopes) - 1):
            if (
                slopes[i] + self.concavity_tolerance
                < slopes[i + 1]
            ):
                raise RuntimeError(
                    "Нарушена вогнутость функции ценности: "
                    f"наклон участка {i} меньше наклона "
                    f"следующего участка."
                )

        return PiecewiseLinearValue(
            grid=self.grid.copy(),
            values=values.copy(),
            alpha=intercepts,
            beta=slopes,
        )

    # Обратный проход Беллмана
    def backward_pass(self) -> Dict[int, PiecewiseLinearValue]:
        """Построить функции ценности от последней недели к первой."""

        self.value_functions = {}

        # Терминальное условие V13(S) = 0.

        for week in range(
            self.params.planning_horizon,
            0,
            -1,
        ):
            values = np.zeros(len(self.grid), dtype=float)

            if week == self.params.planning_horizon:
                next_value = None
            else:
                next_value = self.value_functions[week + 1]

            for index, stock in enumerate(self.grid):
                weekly_solution = self._solve_week(
                    week=week,
                    start_stock=float(stock),
                    next_value=next_value,
                )

                values[index] = weekly_solution.objective_value

            self.value_functions[week] = (
                self._build_value_function(values)
            )

        return self.value_functions


    # Прямой проход: восстановление плана
    def forward_pass(self) -> List[WeeklySolution]:
        """Восстановить производственный план в прямом направлении."""

        if not self.value_functions:
            raise RuntimeError(
                "Сначала необходимо выполнить обратный проход Беллмана."
            )

        current_stock = self.params.warehouse.initial_stock
        production_plan: List[WeeklySolution] = []
        self.weekly_gaps = []

        for week in range(
            1,
            self.params.planning_horizon + 1,
        ):
            if week == self.params.planning_horizon:
                next_value = None
            else:
                next_value = self.value_functions[week + 1]

            weekly_solution = self._solve_week(
                week=week,
                start_stock=current_stock,
                next_value=next_value,
            )

            # Сравнение точного LP при фактическом запасе со значением
            # функции Беллмана, заданной в узлах сетки.
            #
            # Фактический запас лежит между узлами сетки. Функция ценности
            # вогнута, поэтому хорда между узлами проходит не выше самой
            # функции, и значит всегда
            #     LP(S) >= интерполяция(S).
            # Равенство здесь не требуется: нужна лишь неотрицательность.
            grid_value = self._interpolate_value(
                self.value_functions[week],
                current_stock,
            )

            gap = weekly_solution.objective_value - grid_value
            self.weekly_gaps.append(gap)

            print(f"\nСравнение LP и сетки, неделя {week}")
            print("Начальный запас:", current_stock)
            print("Значение LP (точное):", weekly_solution.objective_value)
            print("Значение по сетке (интерполяция):", grid_value)
            print("Разность LP - сетка (должна быть >= 0):", gap)

            if gap < -self._tolerance_for(weekly_solution.objective_value):
                raise RuntimeError(
                    f"Неделя {week}: LP хуже интерполяции по сетке "
                    f"(разность {gap:.6g}). Это противоречит вогнутости "
                    f"функции ценности: проверьте решение LP."
                )

            production_plan.append(weekly_solution)

            if week < self.params.planning_horizon:
                next_week_value = self._interpolate_value(
                    self.value_functions[week + 1],
                    weekly_solution.end_stock,
                )

                difference = (
                    weekly_solution.continuation_value
                    - next_week_value
                )

                print(f"\nПроверка перехода {week} -> {week + 1}")
                print(
                    "Стоимость продолжения:",
                    weekly_solution.continuation_value,
                )
                print(
                    "Значение следующей недели:",
                    next_week_value,
                )
                print("Разница:", difference)

            current_stock = weekly_solution.end_stock

        return production_plan


    # Полный цикл решения
    def solve(self) -> BellmanResult:
        """Выполнить полный цикл оптимизации."""

        self.total_lp_solves = 0
        production_plan = []
        total_profit = None

        try:
            self.backward_pass()

            production_plan = self.forward_pass()

            # Вывод диагностики восстановленного плана.
            print("\nДиагностика восстановленного плана:")

            for solution in production_plan:
                calculated_objective = (
                    solution.weekly_profit
                    + solution.continuation_value
                )

                print(f"\nНеделя {solution.week}")
                print("Начальный запас:", solution.start_stock)
                print("Конечный запас:", solution.end_stock)
                print("Производство:", solution.production)
                print("Ожидаемая прибыль:", solution.weekly_profit)
                print("Стоимость продолжения:", solution.continuation_value)
                print("Значение целевой функции:", solution.objective_value)
                print(
                    "Разница внутри LP:",
                    solution.objective_value - calculated_objective,
                )

            total_profit = sum(
                solution.weekly_profit
                for solution in production_plan
            )

            # Проверка соответствия значения Беллмана
            # восстановленной ожидаемой прибыли.
            initial_stock = self.params.warehouse.initial_stock

            initial_value = self._interpolate_value(
                self.value_functions[1],
                initial_stock,
            )

            # Восстановленный план строится по точному LP при фактических
            # (непрерывных) запасах, а V1(S0) - по интерполяции в узлах.
            # Поэтому правильная проверка - не равенство, а неравенство
            #     восстановленная прибыль >= V1(S0).
            # Кроме того, разность равна сумме недельных разностей
            # (телескопическое тождество), что проверяется отдельно.
            approximation_gap = total_profit - initial_value
            sum_of_weekly_gaps = sum(self.weekly_gaps)

            print("\nДиагностика функции Беллмана:")
            print(f"Значение по сетке V1({initial_stock}): {initial_value:.10f}")
            print(f"Прибыль восстановленного плана: {total_profit:.10f}")
            print(
                "Разность (план - V1), должна быть >= 0: "
                f"{approximation_gap:.10f}"
            )
            print(f"Сумма недельных разностей: {sum_of_weekly_gaps:.10f}")

            tolerance = self._tolerance_for(total_profit)

            if approximation_gap < -tolerance:
                raise RuntimeError(
                    "Восстановленная прибыль меньше значения функции "
                    "Беллмана V1(S0): нарушено ожидаемое неравенство."
                )

            if abs(approximation_gap - sum_of_weekly_gaps) > (
                self._sum_tolerance(len(self.weekly_gaps), total_profit)
            ):
                raise RuntimeError(
                    "Не выполняется тождество: разность плана и V1(S0) "
                    "должна равняться сумме недельных разностей "
                    "(проверьте согласованность продолжения z и сетки)."
                )

            return BellmanResult(
                status="optimal",
                value_functions=self.value_functions,
                production_plan=production_plan,
                total_expected_profit=float(total_profit),
                total_lp_solves=self.total_lp_solves,
                grid_start_value=float(initial_value),
                approximation_gap=float(approximation_gap),
            )

        except (ValueError, RuntimeError) as error:
            return BellmanResult(
                status=f"error: {error}",
                value_functions=self.value_functions,
                production_plan=production_plan,
                total_expected_profit=(
                    float(total_profit) if total_profit is not None else None
                ),
                total_lp_solves=self.total_lp_solves,
            )


    # Интерполяция функции ценности
    @staticmethod
    def _interpolate_value(
        value_function: PiecewiseLinearValue,
        stock: float,
    ) -> float:
        """Вычислить значение функции на заданном запасе."""

        return float(
            np.interp(
                stock,
                value_function.grid,
                value_function.values,
            )
        )



# Удобная функция запуска
def solve_bellman(
    params: ModelParameters,
) -> BellmanResult:
    """Запустить оптимизацию EcoFiber методом Беллмана."""

    solver = BellmanSolver(params)
    return solver.solve()
