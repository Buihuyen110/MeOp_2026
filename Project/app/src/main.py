
"""
main.py

Главный модуль системы оптимизации производственной программы EcoFiber.
"""

from solvers.solver_interface import SolverInterface
from data_io.input_reader import load_parameters
from data_io.output_writer import save_result
from data_io.logger import get_logger


def print_results(params, result):
    """Вывести результаты оптимизации."""

    print("\n" + "=" * 65)
    print("РЕЗУЛЬТАТЫ ОПТИМИЗАЦИИ ECOFIBER")
    print("=" * 65)

    print(f"\nСтатус решения: {result.status}")

    if result.total_expected_profit is not None:
        print(
            "Ожидаемая прибыль за весь период: "
            f"{result.total_expected_profit:,.2f} VND"
        )

    print(f"Количество LP-решений: {result.total_lp_solves}")

    if not result.production_plan:
        print("\nПроизводственный план отсутствует.")
        return

    print("\nПРОИЗВОДСТВЕННЫЙ ПЛАН")
    print("-" * 65)

    for solution in result.production_plan:
        print(f"\nНеделя {solution.week}")
        print(f"Начальный запас сырья: {solution.start_stock:.2f} кг")

        print("Объем производства:")

        for product, quantity in zip(
            params.products,
            solution.production,
        ):
            print(f"  {product.name}: {quantity:.2f} шт.")

        print(f"Сверхурочная работа M1: {solution.overtime_m1:.2f} ч")
        print(f"Сверхурочная работа M2: {solution.overtime_m2:.2f} ч")
        print(f"Дополнительная багасса: {solution.extra_bagasse:.2f} кг")
        print(f"Конечный запас сырья: {solution.end_stock:.2f} кг")
        print(f"Прибыль за неделю: {solution.weekly_profit:,.2f} VND")

    print("\n" + "=" * 65)


def main():
    logger = get_logger()

    try:
        logger.info("Начало работы приложения.")

        # Загрузка и проверка входных параметров.
        params = load_parameters()

        logger.log_start(params)

        # Запуск оптимизации через единый интерфейс.
        solver = SolverInterface(method="bellman")
        result = solver.solve(params)

        # Запись результатов в журнал.
        logger.log_result(result)

        # Вывод результатов в консоль.
        print_results(params, result)

        # Сохранение результатов в JSON.
        output_path = save_result(result)
        logger.info("Результаты сохранены: %s", output_path)

        if result.status != "optimal":
            logger.error("Оптимизация не завершилась успешно.")

    except Exception as error:
        logger.log_exception("Ошибка выполнения приложения", error)
        raise


if __name__ == "__main__":
    main()
