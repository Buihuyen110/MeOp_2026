"""
output_writer.py

Сохранение результатов оптимизации EcoFiber в JSON-файл.
"""

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from ..solvers.bellman import BellmanResult, PiecewiseLinearValue, WeeklySolution

PathLike = Union[str, Path]


class OutputWriter:
    """Сериализатор и сохранение результатов решения модели."""

    def __init__(self, file_path: Optional[PathLike] = None):
        if file_path is None:
            self.file_path = (
                Path(__file__).resolve().parents[2]
                / "data"
                / "results"
                / "solution.json"
            )
        else:
            self.file_path = Path(file_path).expanduser().resolve()

    def write_result(self, result: BellmanResult) -> Path:
        """Сохранить полный результат решения в JSON."""

        if not isinstance(result, BellmanResult):
            raise TypeError(
                "result должен быть объектом BellmanResult."
            )

        data = self._serialize_result(result)

        self.file_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_path = self.file_path.with_suffix(
            self.file_path.suffix + ".tmp"
        )

        try:
            with temporary_path.open("w", encoding="utf-8") as file:
                json.dump(
                    data,
                    file,
                    ensure_ascii=False,
                    indent=4,
                    allow_nan=False,
                )
                file.write("\n")

            os.replace(temporary_path, self.file_path)

        except (OSError, TypeError, ValueError) as error:
            if temporary_path.exists():
                temporary_path.unlink()

            raise RuntimeError(
                f"Не удалось сохранить результат в "
                f"{self.file_path}: {error}"
            ) from error

        return self.file_path

    def _serialize_result(
        self,
        result: BellmanResult,
    ) -> Dict[str, Any]:
        """Преобразовать результат Беллмана в JSON-совместимый словарь."""

        return {
            "status": result.status,
            "scenario_structure": {
                "sales_array_order": [
                    "demand_scenario",
                    "quality_scenario",
                    "product",
                ],
            },
            "summary": {
                "total_expected_profit": self._finite_number(
                    result.total_expected_profit,
                    "total_expected_profit",
                ),
                "total_overtime_m1_hours": self._finite_number(
                    sum(week.overtime_m1 for week in result.production_plan),
                    "total_overtime_m1_hours",
                ),
                "total_overtime_m2_hours": self._finite_number(
                    sum(week.overtime_m2 for week in result.production_plan),
                    "total_overtime_m2_hours",
                ),
                "total_additional_bagasse_kg": self._finite_number(
                    sum(week.extra_bagasse for week in result.production_plan),
                    "total_additional_bagasse_kg",
                ),
                "total_lp_solves": int(result.total_lp_solves),
                "grid_start_value": self._finite_number(
                    result.grid_start_value,
                    "grid_start_value",
                ),
                "approximation_gap": self._finite_number(
                    result.approximation_gap,
                    "approximation_gap",
                ),
            },
            "production_plan": [
                self._serialize_week(week)
                for week in result.production_plan
            ],
            "value_functions": {
                str(week): self._serialize_value_function(value_function)
                for week, value_function in sorted(
                    result.value_functions.items()
                )
            },
        }

    def _serialize_week(
        self,
        solution: WeeklySolution,
    ) -> Dict[str, Any]:
        """Преобразовать недельное решение в словарь."""

        production = self._array_to_list(
            solution.production,
            "production",
        )
        sales = self._array_to_list(
            solution.sales,
            "sales",
        )

        return {
            "week": int(solution.week),
            "inventory": {
                "start_stock_kg": self._finite_number(
                    solution.start_stock,
                    "start_stock",
                ),
                "end_stock_kg": self._finite_number(
                    solution.end_stock,
                    "end_stock",
                ),
            },
            "production": production,
            "sales_by_scenario": sales,
            "overtime": {
                "m1_hours": self._finite_number(solution.overtime_m1, "overtime_m1"),
                "m2_hours": self._finite_number(solution.overtime_m2, "overtime_m2"),
            },
            "additional_bagasse_kg": self._finite_number(
                solution.extra_bagasse,
                "extra_bagasse",
            ),
            "sales_dimensions": [
                "demand_scenario",
                "quality_scenario",
                "product",
            ],
            "continuation_value": self._finite_number(
                solution.continuation_value,
                "continuation_value",
            ),
            "weekly_expected_profit": self._finite_number(
                solution.weekly_profit,
                "weekly_profit",
            ),
            "lp_objective_value": self._finite_number(
                solution.objective_value,
                "objective_value",
            ),
            "simplex_iterations": int(solution.simplex_iterations),
        }

    def _serialize_value_function(
        self,
        value_function: PiecewiseLinearValue,
    ) -> Dict[str, Any]:
        """Сохранить узлы и линейные участки функции ценности."""

        return {
            "grid_kg": self._array_to_list(
                value_function.grid,
                "value_function.grid",
            ),
            "values": self._array_to_list(
                value_function.values,
                "value_function.values",
            ),
            "alpha": self._array_to_list(
                value_function.alpha,
                "value_function.alpha",
            ),
            "beta": self._array_to_list(
                value_function.beta,
                "value_function.beta",
            ),
        }

    @staticmethod
    def _array_to_list(
        values: Any,
        field_name: str,
    ) -> list:
        """Преобразовать массив NumPy или последовательность в список."""

        array = np.asarray(values, dtype=float)

        if not np.all(np.isfinite(array)):
            raise ValueError(
                f"Поле '{field_name}' содержит NaN или бесконечность."
            )

        return array.tolist()

    @staticmethod
    def _finite_number(
        value: Optional[float],
        field_name: str,
    ) -> Optional[float]:
        """Проверить числовое значение перед сохранением."""

        if value is None:
            return None

        number = float(value)

        if not math.isfinite(number):
            raise ValueError(
                f"Поле '{field_name}' содержит NaN или бесконечность."
            )

        return number


def save_result(
    result: BellmanResult,
    file_path: Optional[PathLike] = None,
) -> Path:
    """Сохранить результат оптимизации EcoFiber."""

    return OutputWriter(file_path).write_result(result)
