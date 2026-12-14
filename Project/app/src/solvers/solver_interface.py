"""
Единый интерфейс запуска методов оптимизации EcoFiber.

На уровне всей задачи поддерживается метод Беллмана. Внутри него
недельные задачи линейного программирования решаются симплекс-методом.
Поэтому симплекс-метод не регистрируется здесь как отдельный метод
оптимизации полного горизонта.
"""

from __future__ import annotations

from typing import Any, ClassVar

from model.parameters import ModelParameters
from solvers.bellman import BellmanResult, BellmanSolver


class SolverInterface:
    """Единая точка вызова доступных методов решения модели EcoFiber.

    Пример использования::

        interface = SolverInterface(method="bellman")
        result = interface.solve(params)

    Параметры решателя Беллмана при необходимости можно передать
    через именованные аргументы конструктора, например ``tolerance``.
    """

    _SOLVERS: ClassVar[dict[str, type[BellmanSolver]]] = {
        "bellman": BellmanSolver,
    }

    def __init__(self, method: str = "bellman", **solver_options: Any) -> None:
        if not isinstance(method, str) or not method.strip():
            raise ValueError(
                "Необходимо указать название метода решения. "
                f"Доступные методы: {', '.join(self.available_methods)}."
            )

        normalized_method = method.strip().lower()
        if normalized_method not in self._SOLVERS:
            raise ValueError(
                f"Неизвестный метод решения '{method}'. "
                f"Доступные методы: {', '.join(self.available_methods)}."
            )

        self._method = normalized_method
        self._solver_options = dict(solver_options)

    @property
    def method(self) -> str:
        """Название выбранного метода оптимизации."""
        return self._method

    @property
    def available_methods(self) -> tuple[str, ...]:
        """Названия методов, доступных через единый интерфейс."""
        return tuple(self._SOLVERS)

    def solve(self, params: ModelParameters) -> BellmanResult:
        """Запустить выбранный метод для заданных параметров модели.

        Валидация входных данных выполняется модулем ``validation``
        при загрузке параметров. Интерфейс не дублирует эту проверку,
        а отвечает только за выбор и вызов решателя.
        """
        if not isinstance(params, ModelParameters):
            raise TypeError(
                "Параметр params должен иметь тип ModelParameters. "
                f"Получен тип: {type(params).__name__}."
            )

        solver_class = self._SOLVERS[self._method]
        solver = solver_class(params, **self._solver_options)
        return solver.solve()
