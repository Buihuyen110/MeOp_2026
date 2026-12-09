
import time
import numpy as np
import pandas as pd

from optimizer import optimize
from run import get_function


def run_ablation(func_name="holder_table", runs=30, nfe=10000):
    tf = get_function(func_name)

    variants = {
        "Full model": {},
        "Without boundary initialization": {
            "use_boundary_initialization": False
        },
        "Without regional elitism": {
            "use_regional_elitism": False
        },
        "Without adaptive mutation": {
            "use_adaptive_mutation": False
        },
        "Without regional diversity": {
            "use_regional_diversity": False
        },
    }

    results = []

    for variant_name, params in variants.items():
        print(f"\nRunning: {variant_name}")

        for seed in range(runs):
            start_time = time.perf_counter()

            result = optimize(
                f=tf,
                bounds=tf.bounds,
                max_nfe=nfe,
                seed=seed,
                **params
            )

            elapsed = time.perf_counter() - start_time

            results.append({
                "variant": variant_name,
                "seed": seed,
                "best_f": result["f"],
                "nfe": result["nfe"],
                "global_nfe": result.get("global_nfe", np.nan),
                "local_nfe": result.get("local_nfe", np.nan),
                "time_s": elapsed,
            })

    df = pd.DataFrame(results)

    df.to_csv(
        "ablation_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary = (
        df.groupby("variant")
        .agg(
            mean=("best_f", "mean"),
            std=("best_f", "std"),
            min=("best_f", "min"),
            max=("best_f", "max"),
            mean_nfe=("nfe", "mean"),
            mean_time=("time_s", "mean"),
        )
        .reset_index()
    )

    summary.to_csv(
        "ablation_results_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nAblation results saved.")
    print(summary)

    if not (df["nfe"] == nfe).all():
        print("\nWARNING: Some runs did not use the full NFE budget.")
        print(df[df["nfe"] != nfe][["variant", "seed", "nfe"]])
    else:
        print(f"\nAll runs used the full NFE budget: {nfe}")


if __name__ == "__main__":
    run_ablation()
