"""Анализ чувствительности шага сетки Беллмана для EcoFiber."""

import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from data_io.input_reader import load_parameters
from solvers.solver_interface import SolverInterface


APP_DIR = Path(__file__).resolve().parent
CONFIG = APP_DIR.parent / "data" / "default_data.json"
OUTPUT = APP_DIR.parent / "data" / "results" / "sensitivity_analysis.json"
STEPS = (20, 10, 5)
BASELINE_STEP = 10


def main():
    base = load_parameters(CONFIG)
    results = []

    for step in STEPS:
        grid = replace(base.grid, step=step)
        params = replace(base, grid=grid)

        start = perf_counter()
        result = SolverInterface(method="bellman").solve(params)
        elapsed = perf_counter() - start

        plan = result.production_plan
        results.append({
            "delta_S_kg": step,
            "grid_nodes": len(grid.get_nodes()),
            "status": result.status,
            "total_expected_profit_vnd": result.total_expected_profit,
            "grid_start_value_vnd": result.grid_start_value,
            "approximation_gap_vnd": result.approximation_gap,
            "total_lp_solves": result.total_lp_solves,
            "calculation_time_seconds": round(elapsed, 3),
            "total_overtime_m1_hours": sum(w.overtime_m1 for w in plan),
            "total_overtime_m2_hours": sum(w.overtime_m2 for w in plan),
            "total_additional_bagasse_kg": sum(w.extra_bagasse for w in plan),
        })

        print(f"ΔS={step} кг: прибыль={result.total_expected_profit:,.2f}; "
              f"LP={result.total_lp_solves}; время={elapsed:.2f} с")

    baseline = next(
        (r["total_expected_profit_vnd"] for r in results
         if r["delta_S_kg"] == BASELINE_STEP and r["status"] == "optimal"),
        None,
    )

    for row in results:
        profit = row["total_expected_profit_vnd"]
        row["profit_change_vs_baseline_percent"] = (
            round((profit - baseline) / abs(baseline) * 100, 6)
            if baseline not in (None, 0) and profit is not None else None
        )

    summary = {
        "planning_horizon_weeks": base.planning_horizon,
        "number_of_products": len(base.products),
        "number_of_demand_scenarios": len(base.demand_scenarios),
        "number_of_quality_scenarios": len(base.quality_scenarios),
        "number_of_joint_scenarios": (
            len(base.demand_scenarios) * len(base.quality_scenarios)
        ),
        "stock_range_kg": [base.grid.min_stock, base.grid.max_stock],
        "baseline_step_kg": BASELINE_STEP,
        "results": results,
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(summary, ensure_ascii=False, indent=4, allow_nan=False),
        encoding="utf-8",
    )
    print(f"\nСводный файл сохранён: {OUTPUT}")


if __name__ == "__main__":
    main()
