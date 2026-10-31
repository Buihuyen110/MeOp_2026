import sympy as sp

# Объявление символьных переменных
x, y, lam = sp.symbols('x y lambda', real=True)

# Задание целевой функции и ограничения
f = x * y
h = x**2 + y**2 - 8

# Построение функции Лагранжа
L = f + lam * h

# Автоматическое вычисление производных
equations = [
    sp.diff(L, x),
    sp.diff(L, y),
    sp.diff(L, lam)
]

print("\nСистема уравнений Лагранжа:")
for equation in equations:
    sp.pprint(sp.Eq(equation, 0))

# Решение полной системы
solutions = sp.solve(
    equations,
    (x, y, lam),
    dict=True
)

# Отбор действительных решений
real_solutions = []

for solution in solutions:
    values = [solution[x], solution[y], solution[lam]]

    if all(
        value.is_real is True
        for value in values
    ):
        real_solutions.append(solution)

print("\nНайдено действительных решений:",
      len(real_solutions))

# Проверка каждого решения
for index, solution in enumerate(real_solutions, 1):
    x_value = solution[x]
    y_value = solution[y]
    lambda_value = solution[lam]

    constraint_residual = sp.simplify(
        h.subs(solution)
    )

    function_value = sp.simplify(
        f.subs(solution)
    )

    print(f"\nРешение {index}:")
    print(f"x = {x_value}")
    print(f"y = {y_value}")
    print(f"lambda = {lambda_value}")
    print(f"Невязка ограничения = {constraint_residual}")
    print(f"Значение f(x, y) = {function_value}")