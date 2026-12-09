
import numpy as np

import optimizer as OPT
from functions import get_function
from run import run_once


FUNCTION = get_function("holder_table")
NFE = 10_000
RUNS = 30
SEEDS = range(1, RUNS + 1)

EXPERIMENTS = [
    ("GA-only", 0.0),
    ("GA-initialization + Piyavskii", 1.0),
]


def run_experiment(name, local_share):
    print(f"\n{'=' * 65}")
    print(f"Эксперимент: {name}")
    print(f"local_share = {local_share}")
    print(f"{'=' * 65}")

    old_defaults = dict(OPT.DEFAULTS)
    OPT.DEFAULTS["local_share"] = local_share

    results = []

    try:
        for seed in SEEDS:
            out, _ = run_once(FUNCTION, seed, NFE)
            results.append(out)

            print(
                f"seed={seed:2d} | "
                f"f={out['f']:.10f} | "
                f"NFE={out['nfe']:5d} | "
                f"time={out['time_s']:.3f}s | "
                f"{'успех' if out['success'] else 'неудача'}"
            )
    finally:
        OPT.DEFAULTS.clear()
        OPT.DEFAULTS.update(old_defaults)

    values = np.array([r["f"] for r in results])
    nfe_values = np.array([r["nfe"] for r in results])
    times = np.array([r["time_s"] for r in results])
    successes = np.array([r["success"] for r in results])

    print(f"\nИтоги: {name}")
    print(f"Лучшее f:       {values.min():.10f}")
    print(f"Медиана f:      {np.median(values):.10f}")
    print(f"Худшее f:       {values.max():.10f}")
    print(f"Доля успехов:   {successes.mean():.2f}")
    print(f"Среднее NFE:    {nfe_values.mean():.1f}")
    print(f"Медиана NFE:    {np.median(nfe_values):.1f}")
    print(f"Среднее время:  {times.mean():.4f} с")
    print(f"Медиана времени:{np.median(times):.4f} с")


if __name__ == "__main__":
    for experiment_name, share in EXPERIMENTS:
        run_experiment(experiment_name, share)
