
"""
simplex.py

Двухфазный симплекс-метод для решения задач линейного программирования.

Решается задача:

    max c^T x

при ограничениях:

    A x (<=, >=, =) b
    x >= 0

Реализация поддерживает:
- неравенства <= и >=;
- ограничения-равенства =;
- отрицательные правые части;
- искусственные переменные;
- обнаружение несовместности и неограниченности задачи.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class SimplexResult:
    """Результат решения задачи линейного программирования."""

    status: str
    x: Optional[np.ndarray]
    objective_value: Optional[float]
    iterations: int


class SimplexSolver:
    """Решатель задач линейного программирования двухфазным методом."""

    def __init__(
        self,
        tolerance: float = 1e-9,
        max_iterations: int = 10000,
    ):
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.iterations = 0

    def solve(
        self,
        c: Sequence[float],
        A: Sequence[Sequence[float]],
        b: Sequence[float],
        senses: Optional[Sequence[str]] = None,
    ) -> SimplexResult:
        """
        Решить задачу максимизации.

        senses задаёт тип каждого ограничения:
        '<=' — ограничение сверху;
        '>=' — ограничение снизу;
        '='  — равенство.
        """

        c = np.asarray(c, dtype=float)
        b = np.asarray(b, dtype=float)

        if len(A) == 0:
            A = np.empty((0, len(c)), dtype=float)
        else:
            A = np.asarray(A, dtype=float)

        if c.ndim != 1:
            raise ValueError("Вектор c должен быть одномерным.")

        if A.ndim != 2:
            raise ValueError("Матрица A должна быть двумерной.")

        if b.ndim != 1:
            raise ValueError("Вектор b должен быть одномерным.")

        if A.shape[1] != len(c):
            raise ValueError("Размерности A и c не согласованы.")

        if A.shape[0] != len(b):
            raise ValueError("Количество строк A должно совпадать с длиной b.")

        if not np.all(np.isfinite(c)):
            raise ValueError("Вектор c содержит недопустимые значения.")

        if not np.all(np.isfinite(A)):
            raise ValueError("Матрица A содержит недопустимые значения.")

        if not np.all(np.isfinite(b)):
            raise ValueError("Вектор b содержит недопустимые значения.")

        if len(b) == 0:
            if np.any(c > self.tolerance):
                return SimplexResult(
                    status="unbounded",
                    x=None,
                    objective_value=None,
                    iterations=0,
                )

            return SimplexResult(
                status="optimal",
                x=np.zeros(len(c)),
                objective_value=0.0,
                iterations=0,
            )

        if senses is None:
            senses = ["<="] * len(b)

        if len(senses) != len(b):
            raise ValueError("Количество типов ограничений должно совпадать с длиной b.")

        if any(s not in ("<=", ">=", "=") for s in senses):
            raise ValueError("Допустимые типы ограничений: <=, >=, =.")

        self.iterations = 0

        A, b, senses = self._normalize_constraints(A, b, senses)

        (
            tableau,
            basis,
            artificial_columns,
            original_columns,
        ) = self._build_tableau(A, b, senses)

        # ----------------------------------------------------
        # Фаза I
        # ----------------------------------------------------

        if artificial_columns:
            phase_one_cost = np.zeros(tableau.shape[1] - 1)

            for column in artificial_columns:
                phase_one_cost[column] = -1.0

            tableau = self._set_objective(
                tableau,
                basis,
                phase_one_cost,
            )

            status = self._run_simplex(tableau, basis)

            if status == "iteration_limit":
                return self._result("iteration_limit", None, None)

            if status == "unbounded":
                return self._result("infeasible", None, None)

            phase_one_value = tableau[0, -1]

            if phase_one_value < -self.tolerance:
                return self._result("infeasible", None, None)

            tableau, basis = self._remove_artificial_variables(
                tableau,
                basis,
                artificial_columns,
            )

        # ----------------------------------------------------
        # Фаза II
        # ----------------------------------------------------

        phase_two_cost = np.zeros(tableau.shape[1] - 1)
        phase_two_cost[:original_columns] = c

        tableau = self._set_objective(
            tableau,
            basis,
            phase_two_cost,
        )

        status = self._run_simplex(tableau, basis)

        if status != "optimal":
            return self._result(status, None, None)

        solution = np.zeros(len(c))

        for row_index, basic_column in enumerate(basis, start=1):
            if basic_column < original_columns:
                solution[basic_column] = tableau[row_index, -1]

        objective_value = float(np.dot(c, solution))

        return self._result(
            "optimal",
            solution,
            objective_value,
        )

    def _normalize_constraints(self, A, b, senses):
        """Привести правые части ограничений к неотрицательному виду."""

        A = A.copy()
        b = b.copy()
        senses = list(senses)

        for i in range(len(b)):
            if b[i] < -self.tolerance:
                A[i] *= -1
                b[i] *= -1

                if senses[i] == "<=":
                    senses[i] = ">="
                elif senses[i] == ">=":
                    senses[i] = "<="

        return A, b, senses

    def _build_tableau(self, A, b, senses):
        """Построить начальную симплекс-таблицу."""

        number_of_constraints, number_of_variables = A.shape

        extra_columns = sum(
            1 if sense == "<=" else 2
            for sense in senses
        )

        total_columns = number_of_variables + extra_columns

        tableau = np.zeros(
            (number_of_constraints + 1, total_columns + 1)
        )

        tableau[1:, :number_of_variables] = A
        tableau[1:, -1] = b

        basis = []
        artificial_columns = []

        next_column = number_of_variables

        for i, sense in enumerate(senses):
            if sense == "<=":
                tableau[i + 1, next_column] = 1.0
                basis.append(next_column)
                next_column += 1

            elif sense == ">=":
                tableau[i + 1, next_column] = -1.0
                next_column += 1

                tableau[i + 1, next_column] = 1.0
                basis.append(next_column)
                artificial_columns.append(next_column)
                next_column += 1

            else:
                tableau[i + 1, next_column] = 1.0
                basis.append(next_column)
                artificial_columns.append(next_column)
                next_column += 1

        return (
            tableau,
            basis,
            artificial_columns,
            number_of_variables,
        )

    def _set_objective(self, tableau, basis, costs):
        """Сформировать каноническую строку целевой функции."""

        tableau[0, :] = 0.0
        tableau[0, :-1] = -costs

        for row_index, basic_column in enumerate(basis, start=1):
            basic_cost = costs[basic_column]

            if abs(basic_cost) > self.tolerance:
                tableau[0, :] += basic_cost * tableau[row_index, :]

        return tableau

    def _run_simplex(self, tableau, basis):
        """Выполнить симплекс-итерации до получения оптимума."""

        while self.iterations < self.max_iterations:
            reduced_costs = tableau[0, :-1]

            entering_candidates = np.where(
                reduced_costs < -self.tolerance
            )[0]

            if len(entering_candidates) == 0:
                return "optimal"

            entering_column = int(entering_candidates[0])

            pivot_column = tableau[1:, entering_column]

            eligible_rows = np.where(
                pivot_column > self.tolerance
            )[0]

            if len(eligible_rows) == 0:
                return "unbounded"

            ratios = (
                tableau[1:, -1][eligible_rows]
                / pivot_column[eligible_rows]
            )

            minimum_ratio = np.min(ratios)

            tied_rows = eligible_rows[
                np.where(
                    ratios <= minimum_ratio + self.tolerance
                )[0]
            ]

            leaving_row = int(tied_rows[0]) + 1

            self._pivot(
                tableau,
                basis,
                leaving_row,
                entering_column,
            )

            self.iterations += 1

        return "iteration_limit"

    def _pivot(self, tableau, basis, pivot_row, pivot_column):
        """Выполнить преобразование симплекс-таблицы."""

        pivot_value = tableau[pivot_row, pivot_column]

        tableau[pivot_row, :] /= pivot_value

        for row_index in range(tableau.shape[0]):
            if row_index == pivot_row:
                continue

            factor = tableau[row_index, pivot_column]

            if abs(factor) > self.tolerance:
                tableau[row_index, :] -= (
                    factor * tableau[pivot_row, :]
                )

        tableau[
            np.abs(tableau) < self.tolerance
        ] = 0.0

        basis[pivot_row - 1] = pivot_column

    def _remove_artificial_variables(
        self,
        tableau,
        basis,
        artificial_columns,
    ):
        """Удалить искусственные переменные после первой фазы."""

        artificial_set = set(artificial_columns)

        row_index = 1

        while row_index < tableau.shape[0]:
            basic_column = basis[row_index - 1]

            if basic_column not in artificial_set:
                row_index += 1
                continue

            candidates = [
                column
                for column in range(tableau.shape[1] - 1)
                if column not in artificial_set
                and abs(tableau[row_index, column]) > self.tolerance
            ]

            if candidates:
                self._pivot(
                    tableau,
                    basis,
                    row_index,
                    candidates[0],
                )
                row_index += 1
            else:
                if abs(tableau[row_index, -1]) > self.tolerance:
                    raise RuntimeError(
                        "Не удалось удалить искусственную переменную."
                    )

                tableau = np.delete(tableau, row_index, axis=0)
                basis.pop(row_index - 1)

        # Удаление столбцов искусственных переменных.

        keep_columns = [
            column
            for column in range(tableau.shape[1] - 1)
            if column not in artificial_set
        ]

        old_to_new = {
            old_column: new_column
            for new_column, old_column in enumerate(keep_columns)
        }

        tableau = tableau[:, keep_columns + [tableau.shape[1] - 1]]

        basis = [
            old_to_new[column]
            for column in basis
        ]

        return tableau, basis

    def _result(self, status, x, objective_value):
        """Сформировать объект результата."""

        return SimplexResult(
            status=status,
            x=x,
            objective_value=objective_value,
            iterations=self.iterations,
        )


def solve_lp(
    c,
    A,
    b,
    senses=None,
    tolerance=1e-9,
    max_iterations=10000,
):
    """Удобная функция для решения задачи линейного программирования."""

    solver = SimplexSolver(
        tolerance=tolerance,
        max_iterations=max_iterations,
    )

    return solver.solve(c, A, b, senses)
