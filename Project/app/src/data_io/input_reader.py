"""
input_reader.py

Чтение параметров модели EcoFiber из JSON-файла.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Union

from ..model.parameters import (
    DemandScenario,
    QualityScenario,
    GridParameters,
    MachineParameters,
    ModelParameters,
    ProductParameters,
    ProcurementParameters,
    WarehouseParameters,
)
from ..model.validation import validate_parameters


PathLike = Union[str, Path]


class InputReader:
    """Загрузчик и преобразователь входных данных модели."""

    def __init__(self, file_path: Optional[PathLike] = None):
        if file_path is None:
            self.file_path = (
                Path(__file__).resolve().parents[2]
                / "data"
                / "default_data.json"
            )
        else:
            self.file_path = Path(file_path).expanduser().resolve()

    def read_parameters(self) -> ModelParameters:
        """Прочитать JSON и создать объект ModelParameters."""

        if not self.file_path.is_file():
            raise FileNotFoundError(
                f"Файл входных данных не найден: {self.file_path}"
            )

        try:
            with self.file_path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Некорректный JSON в файле {self.file_path}: "
                f"строка {error.lineno}, столбец {error.colno}."
            ) from error
        except OSError as error:
            raise OSError(
                f"Не удалось прочитать файл {self.file_path}: {error}"
            ) from error

        if not isinstance(data, dict):
            raise ValueError(
                "Корневой элемент JSON должен быть объектом."
            )

        params = self._build_parameters(data)
        validate_parameters(params)

        return params

    def _build_parameters(
        self,
        data: Dict[str, Any],
    ) -> ModelParameters:
        """Преобразовать словарь JSON в структуры параметров модели."""

        planning_horizon = self._read_integer(
            data,
            "planning_horizon",
        )

        products_data = self._read_list(data, "products")
        products = tuple(
            ProductParameters(
                name=self._read_string(item, "name", f"products[{index}]"),
                price=self._read_number(item, "price", f"products[{index}]"),
                production_cost=self._read_number(
                    item,
                    "production_cost",
                    f"products[{index}]",
                ),
                good_rate=self._read_number(
                    item,
                    "good_rate",
                    f"products[{index}]",
                ),
                bagasse_usage=self._read_number(
                    item,
                    "bagasse_usage",
                    f"products[{index}]",
                ),
                m1_time=self._read_number(
                    item,
                    "m1_time",
                    f"products[{index}]",
                ),
                m2_time=self._read_number(
                    item,
                    "m2_time",
                    f"products[{index}]",
                ),
            )
            for index, item in enumerate(products_data)
        )

        demand_scenarios_data = self._read_list(data, "demand_scenarios")
        demand_scenarios = tuple(
            DemandScenario(
                name=self._read_string(item, "name", f"demand_scenarios[{index}]"),
                coefficient=self._read_number(
                    item, "coefficient", f"demand_scenarios[{index}]"
                ),
                probability=self._read_number(
                    item, "probability", f"demand_scenarios[{index}]"
                ),
            )
            for index, item in enumerate(demand_scenarios_data)
        )

        quality_scenarios_data = self._read_list(data, "quality_scenarios")
        quality_scenarios = tuple(
            QualityScenario(
                name=self._read_string(item, "name", f"quality_scenarios[{index}]"),
                defect_adjustment=self._read_number(
                    item, "defect_adjustment", f"quality_scenarios[{index}]"
                ),
                probability=self._read_number(
                    item, "probability", f"quality_scenarios[{index}]"
                ),
            )
            for index, item in enumerate(quality_scenarios_data)
        )

        demand_data = self._read_list(data, "base_demand")
        base_demand = tuple(
            tuple(
                self._read_number_value(
                    value,
                    f"base_demand[{week}][{product}]",
                )
                for product, value in enumerate(row)
            )
            if isinstance(row, list)
            else self._raise_type(
                f"base_demand[{week}]",
                "массив значений спроса",
            )
            for week, row in enumerate(demand_data)
        )

        warehouse_data = self._read_object(data, "warehouse")
        warehouse = WarehouseParameters(
            initial_stock=self._read_number(
                warehouse_data,
                "initial_stock",
                "warehouse",
            ),
            weekly_delivery=self._read_number(
                warehouse_data,
                "weekly_delivery",
                "warehouse",
            ),
            max_capacity=self._read_number(
                warehouse_data,
                "max_capacity",
                "warehouse",
            ),
            intermediate_stock_limit=self._read_number(
                warehouse_data,
                "intermediate_stock_limit",
                "warehouse",
            ),
        )

        machines_data = self._read_object(data, "machines")
        machines = MachineParameters(
            m1_capacity=self._read_number(machines_data, "m1_capacity", "machines"),
            m2_capacity=self._read_number(machines_data, "m2_capacity", "machines"),
            m1_overtime_max=self._read_number(machines_data, "m1_overtime_max", "machines"),
            m2_overtime_max=self._read_number(machines_data, "m2_overtime_max", "machines"),
            m1_overtime_cost=self._read_number(machines_data, "m1_overtime_cost", "machines"),
            m2_overtime_cost=self._read_number(machines_data, "m2_overtime_cost", "machines"),
        )

        procurement_data = self._read_object(data, "procurement")
        procurement = ProcurementParameters(
            additional_bagasse_cost=self._read_number(
                procurement_data,
                "additional_bagasse_cost",
                "procurement",
            ),
        )

        grid_data = self._read_object(data, "grid")
        grid = GridParameters(
            min_stock=self._read_number(
                grid_data,
                "min_stock",
                "grid",
            ),
            max_stock=self._read_number(
                grid_data,
                "max_stock",
                "grid",
            ),
            step=self._read_number(
                grid_data,
                "step",
                "grid",
            ),
        )

        return ModelParameters(
            planning_horizon=planning_horizon,
            products=products,
            demand_scenarios=demand_scenarios,
            quality_scenarios=quality_scenarios,
            base_demand=base_demand,
            warehouse=warehouse,
            machines=machines,
            procurement=procurement,
            grid=grid,
        )

    @staticmethod
    def _read_object(
        data: Dict[str, Any],
        key: str,
    ) -> Dict[str, Any]:
        """Получить обязательный вложенный объект."""

        value = InputReader._required_value(data, key)

        if not isinstance(value, dict):
            raise TypeError(f"Поле '{key}' должно быть объектом.")

        return value

    @staticmethod
    def _read_list(
        data: Dict[str, Any],
        key: str,
    ) -> list:
        """Получить обязательный массив."""

        value = InputReader._required_value(data, key)

        if not isinstance(value, list):
            raise TypeError(f"Поле '{key}' должно быть массивом.")

        return value

    @staticmethod
    def _read_integer(
        data: Dict[str, Any],
        key: str,
    ) -> int:
        """Получить целочисленный параметр."""

        value = InputReader._required_value(data, key)

        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"Поле '{key}' должно быть целым числом.")

        return value

    @staticmethod
    def _read_string(
        data: Dict[str, Any],
        key: str,
        context: str,
    ) -> str:
        """Получить непустую строку."""

        value = InputReader._required_value(data, key, context)

        if not isinstance(value, str) or not value.strip():
            raise TypeError(
                f"Поле '{context}.{key}' должно быть непустой строкой."
            )

        return value.strip()

    @staticmethod
    def _read_number(
        data: Dict[str, Any],
        key: str,
        context: str,
    ) -> float:
        """Получить конечное числовое значение."""

        value = InputReader._required_value(data, key, context)
        return InputReader._read_number_value(
            value,
            f"{context}.{key}",
        )

    @staticmethod
    def _read_number_value(
        value: Any,
        field_name: str,
    ) -> float:
        """Проверить числовое значение и преобразовать его к float."""

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"Поле '{field_name}' должно быть числом."
            )

        number = float(value)

        if not math.isfinite(number):
            raise ValueError(
                f"Поле '{field_name}' должно содержать конечное число."
            )

        return number

    @staticmethod
    def _required_value(
        data: Dict[str, Any],
        key: str,
        context: str = "",
    ) -> Any:
        """Проверить наличие обязательного поля."""

        if key not in data:
            field_name = f"{context}.{key}" if context else key
            raise ValueError(
                f"Отсутствует обязательное поле '{field_name}'."
            )

        return data[key]

    @staticmethod
    def _raise_type(field_name: str, expected: str) -> None:
        """Сформировать ошибку типа для некорректного поля."""

        raise TypeError(
            f"Поле '{field_name}' должно быть: {expected}."
        )


def load_parameters(
    file_path: Optional[PathLike] = None,
) -> ModelParameters:
    """Загрузить и проверить параметры модели EcoFiber."""

    return InputReader(file_path).read_parameters()
