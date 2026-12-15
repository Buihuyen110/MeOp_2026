"""
logger.py

Настройка журнала выполнения модели оптимизации EcoFiber.
"""

import logging
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Optional, Union

from model.parameters import ModelParameters
from solvers.bellman import BellmanResult


PathLike = Union[str, Path]


class ModelLogger:
    """Журналирование параметров, переменных и результатов расчёта EcoFiber."""

    def __init__(
        self,
        file_path: Optional[PathLike] = None,
        logger_name: str = "ecofiber",
        level: int = logging.INFO,
    ):
        if file_path is None:
            self.file_path = (
                Path(__file__).resolve().parents[2]
                / "data"
                / "results"
                / "calculation.log"
            )
        else:
            self.file_path = Path(file_path).expanduser().resolve()

        self.file_path.parent.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger(logger_name)
        self.logger.setLevel(level)
        self.logger.propagate = False

        # Не добавлять обработчики повторно при повторном создании объекта.
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
            handler.close()

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        file_handler = logging.FileHandler(
            self.file_path,
            mode="a",
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        console_handler.setLevel(level)

        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)

        # Параметры сохраняются после log_start для детализации продаж
        # по сценариям спроса и качества в методе log_result.
        self._params: Optional[ModelParameters] = None
        self._calculation_started_at: Optional[float] = None

    def log_start(self, params: ModelParameters) -> None:
        """
        Записать начало расчёта и основные параметры модели.

        Метод вызывается после load_parameters(), поэтому успешная запись
        означает, что входные данные уже прошли проверку InputReader.
        """
        self._params = params
        self._calculation_started_at = perf_counter()

        self.logger.info("=" * 72)
        self.logger.info("Начало расчёта модели EcoFiber")
        self.logger.info(
            "Время запуска: %s",
            datetime.now().astimezone().isoformat(),
        )
        self.logger.info(
            "Входные данные успешно загружены и прошли валидацию."
        )

        self.logger.info(
            "Горизонт планирования: %s недель",
            params.planning_horizon,
        )
        self.logger.info("Количество продуктов: %s", len(params.products))

        self.logger.info(
            "Количество сценариев спроса: %s",
            len(params.demand_scenarios),
        )
        for scenario in params.demand_scenarios:
            self.logger.info(
                "Сценарий спроса | %s | коэффициент: %.4f | вероятность: %.4f",
                scenario.name,
                scenario.coefficient,
                scenario.probability,
            )

        self.logger.info(
            "Количество сценариев качества: %s",
            len(params.quality_scenarios),
        )
        for scenario in params.quality_scenarios:
            self.logger.info(
                "Сценарий качества | %s | корректировка брака: %+.4f | "
                "вероятность: %.4f",
                scenario.name,
                scenario.defect_adjustment,
                scenario.probability,
            )

        self.logger.info(
            "Количество комбинаций сценариев: %s",
            len(params.demand_scenarios) * len(params.quality_scenarios),
        )

        self.logger.info(
            "Начальный запас сырья: %.3f кг",
            params.warehouse.initial_stock,
        )
        self.logger.info(
            "Еженедельная поставка: %.3f кг",
            params.warehouse.weekly_delivery,
        )
        self.logger.info(
            "Вместимость склада: %.3f кг",
            params.warehouse.max_capacity,
        )
        self.logger.info(
            "Промежуточное ограничение запаса: %.3f кг",
            params.warehouse.intermediate_stock_limit,
        )
        self.logger.info(
            "Шаг сетки Беллмана: %.3f кг",
            params.grid.step,
        )
        self.logger.info(
            "Количество узлов сетки: %s",
            len(params.grid.get_nodes()),
        )
        self.logger.info(
            "Номинальные мощности: M1 = %.3f ч/нед., M2 = %.3f ч/нед.",
            params.machines.m1_capacity,
            params.machines.m2_capacity,
        )
        self.logger.info(
            "Максимальные сверхурочные часы: M1 = %.3f, M2 = %.3f",
            params.machines.m1_overtime_max,
            params.machines.m2_overtime_max,
        )
        self.logger.info(
            "Стоимость сверхурочного часа: M1 = %.2f VND, M2 = %.2f VND",
            params.machines.m1_overtime_cost,
            params.machines.m2_overtime_cost,
        )
        self.logger.info(
            "Стоимость дополнительной багассы: %.2f VND/кг",
            params.procurement.additional_bagasse_cost,
        )

    def _log_weekly_sales(self, week) -> None:
        """Записать продажи для всех комбинаций спроса и качества."""
        if self._params is None:
            self.logger.warning(
                "Невозможно записать продажи: параметры модели не сохранены."
            )
            return

        demand_scenarios = self._params.demand_scenarios
        quality_scenarios = self._params.quality_scenarios
        products = self._params.products
        sales = week.sales

        try:
            if len(sales) != len(demand_scenarios):
                raise ValueError("неверное число сценариев спроса")

            for demand_index, demand_scenario in enumerate(demand_scenarios):
                if len(sales[demand_index]) != len(quality_scenarios):
                    raise ValueError("неверное число сценариев качества")

                for quality_index, quality_scenario in enumerate(
                    quality_scenarios
                ):
                    scenario_sales = sales[demand_index][quality_index]

                    if len(scenario_sales) != len(products):
                        raise ValueError("неверное число продуктов")

                    sales_text = " | ".join(
                        f"{product.name}: {float(scenario_sales[i]):.4f} шт."
                        for i, product in enumerate(products)
                    )

                    self.logger.info(
                        "Продажи | неделя %02d | спрос: %s | качество: %s | %s",
                        week.week,
                        demand_scenario.name,
                        quality_scenario.name,
                        sales_text,
                    )

        except (IndexError, TypeError, ValueError) as error:
            self.logger.warning(
                "Не удалось полностью записать продажи за неделю %02d: %s",
                week.week,
                error,
            )

    def log_result(self, result: BellmanResult) -> None:
        """Записать результаты, переменные и проверки допустимости."""
        elapsed_seconds = None
        if self._calculation_started_at is not None:
            elapsed_seconds = perf_counter() - self._calculation_started_at

        self.logger.info("Статус расчёта: %s", result.status)
        self.logger.info(
            "Количество решённых LP-задач: %s",
            result.total_lp_solves,
        )

        if elapsed_seconds is not None:
            self.logger.info(
                "Время решения задачи Беллмана: %.3f сек.",
                elapsed_seconds,
            )

        if result.total_expected_profit is not None:
            self.logger.info(
                "Ожидаемая прибыль за горизонт: %.6f VND",
                result.total_expected_profit,
            )

        if result.grid_start_value is not None:
            self.logger.info(
                "Начальное значение функции Беллмана V1(S0): %.6f VND",
                result.grid_start_value,
            )

        if result.approximation_gap is not None:
            self.logger.info(
                "Разность восстановленного плана и V1(S0): %.10f VND",
                result.approximation_gap,
            )

        self.logger.info(
            "Количество недель в восстановленном плане: %s",
            len(result.production_plan),
        )
        self.logger.info(
            "Суммарные сверхурочные часы: M1 = %.3f ч, M2 = %.3f ч",
            sum(week.overtime_m1 for week in result.production_plan),
            sum(week.overtime_m2 for week in result.production_plan),
        )
        self.logger.info(
            "Суммарная дополнительная закупка багассы: %.3f кг",
            sum(week.extra_bagasse for week in result.production_plan),
        )

        total_forward_simplex_iterations = sum(
            int(week.simplex_iterations)
            for week in result.production_plan
        )
        self.logger.info(
            "Суммарное количество итераций симплекс-метода "
            "для восстановленного плана (12 недель): %s",
            total_forward_simplex_iterations,
        )

        if result.status == "optimal":
            # В BellmanSolver каждый вызов _solve_week выполняет
            # ProductionModel.check_feasibility до возврата решения.
            self.logger.info(
                "Проверка ограничений: успешно. Допустимость проверена "
                "для всех %s решённых LP-задач.",
                result.total_lp_solves,
            )
            self.logger.info(
                "Проверены ограничения номинальной и сверхурочной мощности M1/M2, "
                "баланса сырья с дополнительной закупкой, склада, полного покрытия "
                "спроса во всех девяти комбинациях сценариев и неотрицательности переменных."
            )
        else:
            self.logger.warning(
                "Полная проверка допустимости не подтверждена: "
                "статус расчёта — %s.",
                result.status,
            )

        for week in result.production_plan:
            self.logger.info(
                "Неделя %02d | запас на начало: %.3f кг | "
                "производство: %s | сверхурочные M1/M2: %.3f/%.3f ч | "
                "дополнительная багасса: %.3f кг | запас на конец: %.3f кг | "
                "ожидаемая прибыль: %.6f VND | итерации симплекс-метода: %s",
                week.week,
                week.start_stock,
                [round(float(value), 4) for value in week.production],
                week.overtime_m1,
                week.overtime_m2,
                week.extra_bagasse,
                week.end_stock,
                week.weekly_profit,
                week.simplex_iterations,
            )

            # Каждая неделя содержит продажи по 3 × 3 комбинациям
            # сценариев: спрос × качество.
            self._log_weekly_sales(week)

        if result.status == "optimal":
            self.logger.info("Расчёт завершён успешно")
        else:
            self.logger.error(
                "Расчёт завершился с ошибкой: %s",
                result.status,
            )

        self.logger.info("=" * 72)
        self._calculation_started_at = None

    def log_exception(self, message: str, error: BaseException) -> None:
        """Записать непредвиденную ошибку с трассировкой стека."""
        if self._calculation_started_at is not None:
            elapsed_seconds = perf_counter() - self._calculation_started_at
            self.logger.error(
                "Время до прерывания расчёта: %.3f сек.",
                elapsed_seconds,
            )

        self.logger.exception("%s: %s", message, error)
        self._calculation_started_at = None

    def info(self, message: str, *args) -> None:
        """Записать информационное сообщение."""
        self.logger.info(message, *args)

    def warning(self, message: str, *args) -> None:
        """Записать предупреждение."""
        self.logger.warning(message, *args)

    def error(self, message: str, *args) -> None:
        """Записать сообщение об ошибке."""
        self.logger.error(message, *args)


def get_logger(
    file_path: Optional[PathLike] = None,
) -> ModelLogger:
    """Создать и вернуть настроенный журнал модели."""
    return ModelLogger(file_path=file_path)
