# Исходные данные
N = 8  # Общее количество дней

benefits = [
    [None, 6, 11, 15, 22, 26, 29],  # Первый город
    [None, 4, 8, 13, 16, 18, 19],   # Второй город
    [None, 5, 9, 12, 16, 19, 21]    # Третий город
]

limits = [(1, 3), (1, 6), (1, 6)]
city_names = ["Первый город", "Второй город", "Третий город"]
m = len(benefits)

# V[i][n] — максимальная оценка для городов i, ..., m-1, если на них осталось n дней.
V = [[None] * (N + 1) for _ in range(m)]

# U[i][n] — все оптимальные управления на текущем этапе.
U = [[[] for _ in range(N + 1)] for _ in range(m)]

# Этап 1. Последний город.
# Он получает все оставшиеся дни.
for n in range(limits[2][0], limits[2][1] + 1):
    V[2][n] = benefits[2][n]
    U[2][n] = [n]

# Этапы 2 и 3. Второй город, затем первый.
for i in range(m - 2, -1, -1):
    min_days, max_days = limits[i]

    for n in range(N + 1):
        candidates = []

        for x in range(min_days, max_days + 1):
            remaining = n - x

            if remaining < 0:
                continue

            # После текущего города каждому следующему городу должен остаться хотя бы один день.
            if V[i + 1][remaining] is None:
                continue

            score = benefits[i][x] + V[i + 1][remaining]
            candidates.append((score, x))

        if candidates:
            best = max(score for score, x in candidates)
            V[i][n] = best
            U[i][n] = [
                x for score, x in candidates if score == best
            ]

# Вывод таблиц функций Беллмана
for i in range(m - 1, -1, -1):
    print(f"\n{city_names[i]}")

    if i == m - 1:
        print("Дни | V3(n) | Оптимальное управление")
    else:
        print(f"Дни | V{i + 1}(n) | Оптимальное управление")

    for n in range(N + 1):
        if V[i][n] is not None:
            controls = ", ".join(map(str, U[i][n]))
            print(f"{n:3} | {V[i][n]:5} | {controls}")

# Восстановление одного оптимального плана
if V[0][N] is None:
    raise ValueError("Допустимый план не найден.")

plan = []
remaining = N

for i in range(m - 1):
    x = U[i][remaining][0]
    plan.append(x)
    remaining -= x

plan.append(remaining)

# Проверка ограничений
assert sum(plan) == N
assert all(
    limits[i][0] <= plan[i] <= limits[i][1]
    for i in range(m)
)

# Проверка целевой функции
total = sum(benefits[i][plan[i]] for i in range(m))
assert total == V[0][N]

print("\nОптимальное значение:", total)
print("Оптимальный план:", tuple(plan))

for i in range(m):
    print(
        f"{city_names[i]}: {plan[i]} дн., "
        f"оценка {benefits[i][plan[i]]}"
    )

print("Проверка количества дней:", sum(plan), "=", N)
print("Проверка ограничений пройдена.")