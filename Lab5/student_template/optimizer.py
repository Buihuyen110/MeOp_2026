"""BAGA-P: Genetic Algorithm + sequential coordinate Piyavskii refinement.

Variant 3: ГА и метод ломаных Пиявского.
All objective evaluations are counted by Budget.eval().
The public optimize() API and result keys remain compatible with the course template.
"""

from __future__ import annotations

import bisect
import csv
import os
import time
import numpy as np


DEFAULTS = dict(
    pop_size=48,
    local_share=0.95,
    uniform_share=0.70,
    boundary_width=0.12,
    crossover_alpha=0.45,
    mutation_rate=0.18,
    mutation_sigma=0.08,
    tournament_size=3,  # retained for compatibility with older demo.py
    regional_min_size=4,  # retained for compatibility
    diversity_threshold=0.10,
    immigrant_fraction=0.12,
    stagnation_limit=24,
    lipschitz_safety=1.8,
    piyavskii_tol=1e-5,
    piyavskii_initial_points=7,
    piyavskii_max_cycles=6,
    piyavskii_stagnation_cycles=2,
    piyavskii_patience=None,  # None = off (reference behaviour); int = early stop of a slice
    save_csv=True,
    use_boundary_initialization=True,
    use_regional_elitism=False,
    use_adaptive_mutation=True,
    use_regional_diversity=True,
    use_early_stopping=False,
    adaptive_budget=False,  # compatibility only; adaptive allocation is not implemented
    budget_step_share=0.10,
    adaptive_improvement_tol=1e-6,
    adaptive_stop_diversity=0.06,
    adaptive_stagnation_chunks=2,
)


class Budget:
    """Centralized objective-evaluation budget and best feasible solution."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f = f
        self.max_nfe = max(0, int(max_nfe))
        self.lo = np.asarray([b[0] for b in bounds], dtype=float)
        self.hi = np.asarray([b[1] for b in bounds], dtype=float)
        if self.lo.ndim != 1 or len(self.lo) == 0 or np.any(self.hi <= self.lo):
            raise ValueError("bounds must contain valid (lower, upper) pairs")
        self.dim = len(self.lo)
        self.constraints = list(constraints or [])
        self.penalty = float(penalty)
        self.nfe = 0
        self.best_x = None
        self.best_f = np.inf
        self.history = []
        self.switches = []
        self.snapshots = []

    @property
    def left(self):
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(np.asarray(x, dtype=float), self.lo, self.hi)

    def reflect(self, x):
        x = np.asarray(x, dtype=float)
        width = self.hi - self.lo
        y = np.mod(x - self.lo, 2.0 * width)
        return self.lo + np.where(y <= width, y, 2.0 * width - y)

    def violation(self, x):
        return sum(max(0.0, float(g(x))) for g in self.constraints)

    def eval(self, x):
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(x)
        self.nfe += 1
        fx = float(self.f(x))
        violation = self.violation(x)
        if not np.isfinite(fx):
            fx = np.inf
        value = fx + self.penalty * violation
        if violation <= 1e-12 and np.isfinite(fx) and fx < self.best_f:
            self.best_f = fx
            self.best_x = x.copy()
        self.history.append(self.best_f)
        return value

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        arr = np.asarray(points, dtype=float)
        self.snapshots.append((self.nfe, name, arr.copy()))

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2.0
        return {
            "x": x,
            "f": self.best_f,
            "nfe": self.nfe,
            "history": self.history,
            "switches": self.switches,
            "snapshots": self.snapshots,
        }


def boundary_initialization(B, rng, pop_size, uniform_share, boundary_width):
    """Mix space-filling uniform samples with samples close to domain faces."""
    n = max(0, int(pop_size))
    n_uniform = int(round(n * float(np.clip(uniform_share, 0.0, 1.0))))
    population = [rng.uniform(B.lo, B.hi) for _ in range(n_uniform)]
    width_fraction = float(np.clip(boundary_width, 1e-4, 0.5))
    for _ in range(n - n_uniform):
        point = rng.uniform(B.lo, B.hi)
        axis = int(rng.integers(B.dim))
        width = width_fraction * (B.hi[axis] - B.lo[axis])
        if rng.random() < 0.5:
            point[axis] = rng.uniform(B.lo[axis], B.lo[axis] + width)
        else:
            point[axis] = rng.uniform(B.hi[axis] - width, B.hi[axis])
        population.append(point)
    return np.asarray(population, dtype=float).reshape((-1, B.dim))


def rank_selection(population, fitness, rng):
    """Linear rank selection; lower objective values receive higher probability."""
    order = np.argsort(fitness)
    ranks = np.empty(len(population), dtype=float)
    ranks[order] = np.arange(len(population), 0, -1, dtype=float)
    probabilities = ranks / ranks.sum()
    return population[int(rng.choice(len(population), p=probabilities))].copy()


def population_diversity(population, B):
    """Mean nearest-neighbour distance, normalized by the domain diagonal."""
    if len(population) < 2:
        return 0.0
    normalized = (population - B.lo) / (B.hi - B.lo)
    delta = normalized[:, None, :] - normalized[None, :, :]
    distances = np.sqrt(np.sum(delta * delta, axis=2))
    np.fill_diagonal(distances, np.inf)
    return float(np.mean(np.min(distances, axis=1)))


def select_diverse_elites(population, fitness, B, max_elites):
    """Keep high-quality elites while avoiding near-duplicate survivors."""
    order = np.argsort(fitness)
    selected = []
    normalized = (population - B.lo) / (B.hi - B.lo)
    min_distance = 0.035
    for idx in order:
        candidate = normalized[idx]
        if not selected:
            selected.append(int(idx))
        else:
            distances = [
                np.linalg.norm(candidate - normalized[j]) for j in selected
            ]
            if min(distances) >= min_distance:
                selected.append(int(idx))
        if len(selected) >= max_elites:
            break
    if not selected:
        selected = [int(order[0])]
    return [population[i].copy() for i in selected], [float(fitness[i]) for i in selected]


def blx_alpha_crossover(a, b, rng, alpha, B):
    distance = np.abs(a - b)
    left = np.minimum(a, b) - alpha * distance
    right = np.maximum(a, b) + alpha * distance
    return B.reflect(rng.uniform(left, right))


def adaptive_gaussian_mutation(
    child, rng, B, base_rate, base_sigma, diversity, threshold
):
    """Increase mutation pressure gradually when population diversity collapses."""
    if diversity < threshold:
        pressure = min(
            2.5,
            1.0 + (threshold - diversity) / max(threshold, 1e-12) * 1.5,
        )
    else:
        pressure = max(0.65, 1.0 - (diversity - threshold) * 1.5)
    rate = float(np.clip(base_rate * pressure, 0.02, 0.85))
    sigma_factor = float(np.clip(pressure, 0.65, 2.5))
    result = child.copy()
    for j in range(B.dim):
        if rng.random() < rate:
            result[j] += rng.normal(
                0.0, base_sigma * sigma_factor * (B.hi[j] - B.lo[j])
            )
    return B.reflect(result)


def inject_random_immigrants(population, fitness, B, rng, fraction, stop_nfe, elite_count):
    """Replace the worst non-elite individuals with fresh global samples."""
    population = np.asarray(population, dtype=float).copy()
    fitness = np.asarray(fitness, dtype=float).copy()
    count = max(1, int(round(len(population) * fraction)))
    first_replaceable = min(max(0, elite_count), len(population) - 1)
    for _ in range(count):
        if B.nfe >= stop_nfe or first_replaceable >= len(population):
            break
        worst = first_replaceable + int(np.argmax(fitness[first_replaceable:]))
        point = rng.uniform(B.lo, B.hi)
        value = B.eval(point)
        population[worst] = point
        fitness[worst] = value
    return population, fitness


def global_stage(
    B, rng, budget, pop_size, uniform_share, boundary_width,
    tournament_size, crossover_alpha, mutation_rate, mutation_sigma,
    regional_min_size, stagnation_limit,
    use_boundary_initialization=True, use_regional_elitism=False,
    use_adaptive_mutation=True, use_regional_diversity=True,
    use_early_stopping=False, diversity_threshold=0.10,
    immigrant_fraction=0.12, state=None, **_,
):
    """Global search using a rank-selected real-coded genetic algorithm."""
    B.stage("BAGA-P: Genetic Algorithm")
    stop = min(B.max_nfe, B.nfe + max(0, int(budget)))
    if stop <= B.nfe:
        return state

    pop_size = max(4, int(pop_size))
    if state is None:
        if use_boundary_initialization:
            population = boundary_initialization(
                B, rng, pop_size, uniform_share, boundary_width
            )
        else:
            population = rng.uniform(B.lo, B.hi, size=(pop_size, B.dim))
        population = population[: min(pop_size, stop - B.nfe)]
        fitness = np.asarray([B.eval(x) for x in population], dtype=float)
        best_seen = B.best_f
        stagnant = 0
        generation = 0
    else:
        population = np.asarray(state["population"], dtype=float).copy()
        fitness = np.asarray(state["fitness"], dtype=float).copy()
        best_seen = float(state["best_seen"])
        stagnant = int(state["stagnant"])
        generation = int(state["generation"])

    if len(population) < 2:
        return {
            "population": population, "fitness": fitness,
            "best_seen": best_seen, "stagnant": stagnant,
            "generation": generation,
        }

    B.snap("Начальная популяция GA", population)

    while B.nfe < stop and len(population) >= 2:
        generation += 1
        diversity = population_diversity(population, B)
        elite_limit = max(1, min(len(population) // 5, 4))
        if use_regional_elitism:
            # Diversity-aware elitism: retain strong individuals from
            # sufficiently separated locations in the search domain.
            elites, elite_values = select_diverse_elites(
                population, fitness, B, elite_limit
            )
        else:
            # Baseline elitism: retain the best objective values directly.
            elite_indices = np.argsort(fitness)[:elite_limit]
            elites = [population[i].copy() for i in elite_indices]
            elite_values = [float(fitness[i]) for i in elite_indices]
        next_population = [x.copy() for x in elites]
        next_fitness = list(elite_values)

        while len(next_population) < pop_size and B.nfe < stop:
            p1 = rank_selection(population, fitness, rng)
            p2 = rank_selection(population, fitness, rng)
            child = blx_alpha_crossover(p1, p2, rng, crossover_alpha, B)
            if use_adaptive_mutation:
                child = adaptive_gaussian_mutation(
                    child, rng, B, mutation_rate, mutation_sigma,
                    diversity, diversity_threshold,
                )
            else:
                for j in range(B.dim):
                    if rng.random() < mutation_rate:
                        child[j] += rng.normal(
                            0.0, mutation_sigma * (B.hi[j] - B.lo[j])
                        )
                child = B.reflect(child)
            value = B.eval(child)
            next_population.append(child)
            next_fitness.append(value)

        population = np.asarray(next_population, dtype=float)
        fitness = np.asarray(next_fitness, dtype=float)

        if (
            use_regional_diversity
            and B.nfe < stop
            and population_diversity(population, B) < diversity_threshold
        ):
            population, fitness = inject_random_immigrants(
                population, fitness, B, rng, immigrant_fraction,
                stop, len(elites),
            )

        if len(population) > pop_size:
            order = np.argsort(fitness)[:pop_size]
            population, fitness = population[order], fitness[order]

        if B.best_f < best_seen - 1e-12:
            best_seen, stagnant = B.best_f, 0
        else:
            stagnant += 1

        if generation == 1 or generation % 10 == 0:
            B.snap(f"Поколение {generation}", population)
        if use_early_stopping and stagnant >= stagnation_limit:
            break

    B.snap("Конец GA", population)
    return {
        "population": population, "fitness": fitness,
        "best_seen": best_seen, "stagnant": stagnant,
        "generation": generation,
    }


def estimate_lipschitz(points, safety_factor, previous=None):
    """Return a conservative empirical slope estimate for one coordinate slice.

    `points` is either a dict {x: f(x)} or a pair of arrays (xs, fs) sorted by x.
    This estimate is not a certified global Lipschitz constant. Consequently,
    the Piyavskii stage is used as a heuristic bounded refinement procedure.
    """
    if isinstance(points, dict):
        ordered = sorted(points.items())
        xs = np.asarray([p[0] for p in ordered], dtype=float)
        fs = np.asarray([p[1] for p in ordered], dtype=float)
    else:
        xs, fs = np.asarray(points[0], dtype=float), np.asarray(points[1], dtype=float)
    finite = np.isfinite(xs) & np.isfinite(fs)
    xs, fs = xs[finite], fs[finite]
    observed_max = 0.0
    if len(xs) >= 2:
        dx = np.diff(xs)
        valid = dx > 1e-14
        if np.any(valid):
            slopes = np.abs(np.diff(fs))[valid] / dx[valid]
            slopes = slopes[np.isfinite(slopes)]
            if len(slopes):
                observed_max = float(slopes.max())
    safety = max(1.0, float(safety_factor))
    estimate = max(1e-10, safety * observed_max)
    # Keep the estimate non-decreasing as new observations are added.
    if previous is not None and np.isfinite(previous):
        estimate = max(estimate, float(previous))
    return estimate


def piyavskii_1d(
    B, coordinate, fixed_value, start_point, start_value,
    budget, safety_factor, tolerance, initial_points=7, patience=None,
):
    """One-dimensional Piyavskii refinement on a closed bounded interval."""
    axis = int(coordinate)
    if axis < 0 or axis >= B.dim:
        raise ValueError("coordinate index is outside the search dimension")
    other_indices = [i for i in range(B.dim) if i != axis]
    if len(other_indices) != 1:
        raise ValueError("coordinate Piyavskii currently requires a 2D problem")
    other = other_indices[0]
    lo, hi = float(B.lo[axis]), float(B.hi[axis])
    stop = min(B.max_nfe, B.nfe + max(0, int(budget)))
    key0 = float(np.clip(start_point[axis], lo, hi))
    cache = {key0: float(start_value)}
    keys, vals = [key0], [float(start_value)]  # kept sorted by key (no re-sorting)

    def evaluate(t):
        key = float(np.clip(t, lo, hi))
        if key not in cache and B.nfe < stop:
            point = np.asarray(start_point, dtype=float).copy()
            point[axis] = key
            point[other] = fixed_value
            value = B.eval(point)
            cache[key] = value
            pos = bisect.bisect_left(keys, key)
            keys.insert(pos, key)
            vals.insert(pos, value)
        return cache.get(key, np.inf)

    # Include both boundaries and the current coordinate in the initial design.
    grid = np.linspace(lo, hi, max(3, int(initial_points)))
    for t in grid:
        if B.nfe >= stop:
            break
        evaluate(float(t))

    lipschitz = None
    tol = max(float(tolerance), 1e-12)
    best_seen, idle = min(cache.values()), 0
    while B.nfe < stop and len(cache) >= 2:
        if patience is not None and idle >= int(patience):
            break  # optional early stop: no progress on this slice
        xs = np.asarray(keys, dtype=float)
        fs = np.asarray(vals, dtype=float)
        lipschitz = estimate_lipschitz((xs, fs), safety_factor, lipschitz)
        widths = np.diff(xs)
        valid = widths > tol
        if not np.any(valid):
            break

        a, b = xs[:-1][valid], xs[1:][valid]
        fa, fb = fs[:-1][valid], fs[1:][valid]
        widths = b - a

        # Piyavskii lower estimate for each adjacent interval.
        lower = 0.5 * (fa + fb) - 0.5 * lipschitz * widths
        candidates = 0.5 * (a + b) - (fb - fa) / (2.0 * lipschitz)

        # Keep candidates strictly inside their interval and away from duplicates.
        margins = np.minimum(widths * 0.25, np.maximum(1e-12, tol * 0.1))
        candidates = np.clip(candidates, a + margins, b - margins)
        best_idx = int(np.lexsort((-widths, lower))[0])
        candidate = float(candidates[best_idx])

        old_size = len(cache)
        evaluate(candidate)
        current_best = min(cache.values())
        if current_best < best_seen - 1e-12 * max(1.0, abs(best_seen)):
            best_seen, idle = current_best, 0
        else:
            idle += 1
        if len(cache) == old_size:
            # Numerical fallback: bisect the widest interval not yet resolved.
            widest = int(np.argmax(widths))
            fallback = float(0.5 * (a[widest] + b[widest]))
            if fallback in cache:
                break
            evaluate(fallback)
            if len(cache) == old_size:
                break

    best_t, best_value = min(cache.items(), key=lambda item: item[1])
    result = np.asarray(start_point, dtype=float).copy()
    result[axis] = best_t
    return result, best_value


def local_stage(
    B, rng, budget, lipschitz_safety, piyavskii_tol,
    piyavskii_initial_points=7, piyavskii_max_cycles=6,
    piyavskii_stagnation_cycles=2, max_cycles=None,
    stagnation_cycles=None, piyavskii_patience=None, **_,
):
    """Sequential alternating coordinate refinement with fair budget slices."""
    if B.best_x is None or budget <= 0 or B.left <= 0:
        return
    if B.dim != 2:
        raise ValueError("Coordinate Piyavskii refinement requires a 2D problem.")

    stop = min(B.max_nfe, B.nfe + max(0, int(budget)))
    cycles_limit = max(1, int(max_cycles if max_cycles is not None else piyavskii_max_cycles))
    stagnation_limit = max(
        1,
        int(stagnation_cycles if stagnation_cycles is not None
            else piyavskii_stagnation_cycles),
    )
    stagnant_cycles = 0
    cycle = 0
    B.stage("BAGA-P: Sequential Coordinate Piyavskii")

    while B.nfe < stop and cycle < cycles_limit and stagnant_cycles < stagnation_limit:
        cycle += 1
        cycle_best = B.best_f
        cycles_left = cycles_limit - cycle + 1

        for axis in (0, 1):
            remaining = stop - B.nfe
            if remaining <= 0:
                break

            # Reserve budget for both coordinates and subsequent cycles.
            slices_left = 2 * cycles_left - axis
            slice_budget = max(1, remaining // max(1, slices_left))
            current = B.best_x.copy()
            current_value = B.best_f
            B.stage(f"Piyavskii: цикл {cycle}, координата x{axis + 1}")

            piyavskii_1d(
                B, axis, current[1 - axis], current, current_value,
                min(slice_budget, stop - B.nfe), lipschitz_safety,
                piyavskii_tol, piyavskii_initial_points, piyavskii_patience,
            )

        improvement = cycle_best - B.best_f
        threshold = 1e-12 * max(1.0, abs(cycle_best))
        if improvement > threshold:
            stagnant_cycles = 0
        else:
            stagnant_cycles += 1

    B.stage("Конец Piyavskii")


def _csv_filename(row):
    """Choose a CSV file whose existing header matches this result schema."""
    base_names = (
        "optimization_results.csv",
        "optimization_results_bagap.csv",
        "optimization_results_bagap_v2.csv",
        "optimization_results_bagap_v3.csv",
    )
    expected = list(row.keys())
    for filename in base_names:
        if not os.path.exists(filename) or os.path.getsize(filename) == 0:
            return filename
        try:
            with open(filename, "r", newline="", encoding="utf-8") as file:
                header = next(csv.reader(file), [])
            if header == expected:
                return filename
        except (OSError, csv.Error):
            continue
    index = 4
    while True:
        filename = f"optimization_results_bagap_v{index}.csv"
        if not os.path.exists(filename) or os.path.getsize(filename) == 0:
            return filename
        try:
            with open(filename, "r", newline="", encoding="utf-8") as file:
                header = next(csv.reader(file), [])
            if header == expected:
                return filename
        except (OSError, csv.Error):
            pass
        index += 1


def save_run_to_csv(result, seed, max_nfe, elapsed_s, params):
    """Append one run while preserving existing CSV files with older schemas."""
    local_share = float(params.get("local_share", 0.95))
    if np.isclose(local_share, 0.0):
        method = "GA-only"
    elif np.isclose(local_share, 0.95):
        method = "GA-5%+Piyavskii-95%"
    elif np.isclose(local_share, 0.30):
        method = "BAGA-P-70/30"
    else:
        method = f"GA-{1.0 - local_share:.2f}+Piyavskii-{local_share:.2f}"

    row = {
        "method": method,
        "seed": seed,
        "max_nfe": max_nfe,
        "nfe": result["nfe"],
        "x1": result["x"][0],
        "x2": result["x"][1],
        "f": result["f"],
        "time_s": elapsed_s,
        "local_share": local_share,
        "pop_size": params.get("pop_size"),
        "mutation_rate": params.get("mutation_rate"),
        "mutation_sigma": params.get("mutation_sigma"),
        "diversity_threshold": params.get("diversity_threshold"),
        "immigrant_fraction": params.get("immigrant_fraction"),
        "global_nfe": result.get("global_nfe", 0),
        "local_nfe": result.get("local_nfe", 0),
        "global_budget": result.get("global_budget", 0),
        "local_budget": result.get("local_budget", 0),
        "global_budget_share": result.get("global_budget_share", 0.0),
        "local_budget_share": result.get("local_budget_share", 0.0),
        "global_nfe_share": result.get("global_nfe_share", 0.0),
        "local_nfe_share": result.get("local_nfe_share", 0.0),
    }
    filename = _csv_filename(row)
    exists = os.path.isfile(filename) and os.path.getsize(filename) > 0
    with open(filename, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=row.keys())
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    """Run the sequential BAGA-P hybrid under a strict total NFE budget."""
    start_time = time.perf_counter()
    p = {**DEFAULTS, **params}
    if p.get("adaptive_budget", False):
        raise ValueError(
            "adaptive_budget=True is not implemented; use the fixed sequential budget split."
        )
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)

    requested_local_share = float(p["local_share"])
    if not np.isfinite(requested_local_share):
        raise ValueError("local_share must be a finite number")
    local_share = float(np.clip(requested_local_share, 0.0, 1.0))

    # GA must produce a starting point before the Piyavskii stage.
    # Even for local_share=1.0, reserve a minimal initialization budget for GA.
    if local_share >= 1.0 and B.max_nfe > 0:
        global_budget = min(B.max_nfe, max(2, int(p.get("pop_size", 48))))
        local_budget = B.max_nfe - global_budget
    else:
        local_budget = int(B.max_nfe * local_share)
        global_budget = B.max_nfe - local_budget

    global_start = B.nfe
    if global_budget > 0:
        global_stage(B, rng, global_budget, **p)
    global_nfe = B.nfe - global_start

    local_start = B.nfe
    if local_budget > 0 and B.best_x is not None and B.left > 0:
        local_stage(B, rng, min(local_budget, B.left), **p)
    local_nfe = B.nfe - local_start

    result = B.result()
    result["global_nfe"] = global_nfe
    result["local_nfe"] = local_nfe
    result["global_budget"] = global_budget
    result["local_budget"] = local_budget
    result["global_budget_share"] = global_budget / max(1, B.max_nfe)
    result["local_budget_share"] = local_budget / max(1, B.max_nfe)
    result["global_nfe_share"] = global_nfe / max(1, result["nfe"])
    result["local_nfe_share"] = local_nfe / max(1, result["nfe"])

    elapsed_s = time.perf_counter() - start_time
    result["time_s"] = elapsed_s
    if p.get("save_csv") or os.environ.get("BAGAP_SAVE_CSV") == "1":
        save_run_to_csv(result, seed, B.max_nfe, elapsed_s, p)
    return result
