"""Параметры математической модели EcoFiber."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ProductParameters:
    """Характеристики одного вида продукции."""

    name: str
    price: float
    production_cost: float
    good_rate: float
    bagasse_usage: float
    m1_time: float
    m2_time: float


@dataclass(frozen=True)
class DemandScenario:
    """Сценарий спроса."""

    name: str
    coefficient: float
    probability: float


@dataclass(frozen=True)
class QualityScenario:
    """Сценарий качества продукции через корректировку доли брака."""

    name: str
    defect_adjustment: float
    probability: float


@dataclass(frozen=True)
class WarehouseParameters:
    """Параметры запасов и регулярных поставок сырья."""

    initial_stock: float
    weekly_delivery: float
    max_capacity: float
    intermediate_stock_limit: float


@dataclass(frozen=True)
class MachineParameters:
    """Номинальная мощность и параметры сверхурочной работы оборудования."""

    m1_capacity: float
    m2_capacity: float
    m1_overtime_max: float = 7.0
    m2_overtime_max: float = 7.0
    m1_overtime_cost: float = 23000.0
    m2_overtime_cost: float = 19000.0


@dataclass(frozen=True)
class ProcurementParameters:
    """Параметры дополнительной закупки багассы."""

    additional_bagasse_cost: float


@dataclass(frozen=True)
class GridParameters:
    """Параметры дискретизации состояния для метода Беллмана."""

    min_stock: float
    max_stock: float
    step: float

    @property
    def number_of_intervals(self) -> int:
        return round((self.max_stock - self.min_stock) / self.step)

    @property
    def number_of_nodes(self) -> int:
        return self.number_of_intervals + 1

    def get_nodes(self) -> Tuple[float, ...]:
        return tuple(
            self.min_stock + i * self.step
            for i in range(self.number_of_nodes)
        )


@dataclass(frozen=True)
class ModelParameters:
    """Полный набор параметров модели EcoFiber."""

    planning_horizon: int
    products: Tuple[ProductParameters, ...]
    demand_scenarios: Tuple[DemandScenario, ...]
    quality_scenarios: Tuple[QualityScenario, ...]
    base_demand: Tuple[Tuple[float, ...], ...]
    warehouse: WarehouseParameters
    machines: MachineParameters
    procurement: ProcurementParameters
    grid: GridParameters

    @property
    def scenarios(self) -> Tuple[DemandScenario, ...]:
        """Совместимость с прежним именем сценариев спроса."""
        return self.demand_scenarios

    def good_rate(self, product_index: int, quality_index: int) -> float:
        """Вернуть долю годной продукции для заданного сценария качества."""
        baseline_defect = 1.0 - self.products[product_index].good_rate
        scenario_defect = baseline_defect + self.quality_scenarios[
            quality_index
        ].defect_adjustment
        return 1.0 - scenario_defect

    def joint_probability(self, demand_index: int, quality_index: int) -> float:
        """Вычислить вероятность независимой комбинации сценариев."""
        return (
            self.demand_scenarios[demand_index].probability
            * self.quality_scenarios[quality_index].probability
        )


PLANNING_HORIZON = 12

PRODUCTS = (
    ProductParameters("EcoPlate", 900.0, 550.0, 0.97, 0.04444, 0.004, 0.005),
    ProductParameters("EcoBowl", 1300.0, 800.0, 0.96, 0.05556, 0.005, 0.006),
    ProductParameters("EcoBox", 2500.0, 1550.0, 0.95, 0.11111, 0.010, 0.012),
)

DEMAND_SCENARIOS = (
    DemandScenario("low", 0.9, 0.2),
    DemandScenario("base", 1.0, 0.6),
    DemandScenario("high", 1.1, 0.2),
)

QUALITY_SCENARIOS = (
    QualityScenario("high_quality", -0.01, 0.2),
    QualityScenario("base_quality", 0.0, 0.6),
    QualityScenario("low_quality", 0.01, 0.2),
)

BASE_DEMAND = (
    (3960.0, 2700.0, 1530.0),
    (4140.0, 2790.0, 1620.0),
    (4320.0, 2880.0, 1710.0),
    (4500.0, 2970.0, 1800.0),
    (4680.0, 3060.0, 1890.0),
    (4500.0, 3150.0, 1980.0),
    (4320.0, 3240.0, 1890.0),
    (4500.0, 3150.0, 1800.0),
    (4680.0, 3060.0, 1710.0),
    (4500.0, 2970.0, 1800.0),
    (4320.0, 2880.0, 1890.0),
    (4500.0, 2970.0, 1980.0),
)

WAREHOUSE = WarehouseParameters(600.0, 600.0, 1200.0, 600.0)
MACHINES = MachineParameters(70.0, 70.0, 7.0, 7.0, 23000.0, 19000.0)
PROCUREMENT = ProcurementParameters(1400.0)
BELLMAN_GRID = GridParameters(0.0, 600.0, 10.0)

DEFAULT_PARAMETERS = ModelParameters(
    planning_horizon=PLANNING_HORIZON,
    products=PRODUCTS,
    demand_scenarios=DEMAND_SCENARIOS,
    quality_scenarios=QUALITY_SCENARIOS,
    base_demand=BASE_DEMAND,
    warehouse=WAREHOUSE,
    machines=MACHINES,
    procurement=PROCUREMENT,
    grid=BELLMAN_GRID,
)


def get_default_parameters() -> ModelParameters:
    """Вернуть параметры модели по умолчанию."""
    return DEFAULT_PARAMETERS
