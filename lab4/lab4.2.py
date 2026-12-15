from math import isclose, isfinite
from pathlib import Path

LEFT, RIGHT = 1.0, 3.0
RIGHT_VALUE = 31.0 / 9.0
State = tuple[float, float]


def read_step(path: Path) -> float:
    values = path.read_text(encoding="utf-8").split()
    if len(values) != 1:
        raise ValueError("Укажите один шаг сетки h.")
    h = float(values[0])
    if not isfinite(h) or h <= 0.0:
        raise ValueError("Шаг h должен быть конечным положительным числом.")
    return h


def make_grid(h: float) -> list[float]:
    count = (RIGHT - LEFT) / h
    n = round(count)
    if n < 2 or not isclose(count, n, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("Шаг h должен делить отрезок [1, 3] на целое число частей, не меньше двух.")
    return [LEFT + (RIGHT - LEFT) * i / n for i in range(n + 1)]


def exact_solution(x: float) -> float:
    return x + 1.0 + 1.0 / x


def ode_coefficients(x: float) -> tuple[float, float]:
    denominator = x * (2.0 * x + 1.0)
    return 2.0 * (x + 1.0) / denominator, -2.0 / denominator


def rhs(x: float, state: State) -> State:
    y, z = state
    p, q = ode_coefficients(x)
    return z, -p * z - q * y


def advance(state: State, slope: State, h: float) -> State:
    return state[0] + h * slope[0], state[1] + h * slope[1]


def rk4_step(x: float, state: State, h: float) -> State:
    k1 = rhs(x, state)
    k2 = rhs(x + h / 2.0, advance(state, k1, h / 2.0))
    k3 = rhs(x + h / 2.0, advance(state, k2, h / 2.0))
    k4 = rhs(x + h, advance(state, k3, h))
    y, z = (
        value + h / 6.0 * (v1 + 2.0 * v2 + 2.0 * v3 + v4)
        for value, v1, v2, v3, v4 in zip(state, k1, k2, k3, k4)
    )
    return y, z


def shooting(grid: list[float], h: float) -> list[float]:
    state = (1.0, 0.0)
    values = [state[0]]
    for x in grid[:-1]:
        state = rk4_step(x, state, h)
        values.append(state[0])

    y_right, z_right = state
    boundary_response = y_right - z_right
    if abs(boundary_response) < 1e-14:
        raise ValueError("Нельзя подобрать y(1): правое условие не зависит от начального значения.")
    scale = RIGHT_VALUE / boundary_response
    return [scale * y for y in values]


def solve_tridiagonal(
        lower: list[float], diagonal: list[float], upper: list[float], values: list[float]
) -> list[float]:
    diagonal, values = diagonal[:], values[:]
    n = len(diagonal)
    for i in range(n):
        if abs(diagonal[i]) < 1e-14:
            raise ValueError(f"Нулевой ведущий элемент прогонки в строке {i + 1}.")
        if i < n - 1:
            multiplier = lower[i] / diagonal[i]
            diagonal[i + 1] -= multiplier * upper[i]
            values[i + 1] -= multiplier * values[i]

    solution = [0.0] * n
    solution[-1] = values[-1] / diagonal[-1]
    for i in range(n - 2, -1, -1):
        solution[i] = (values[i] - upper[i] * solution[i + 1]) / diagonal[i]
    return solution


def finite_difference(grid: list[float], h: float) -> list[float]:
    lower, diagonal, upper = [], [], []
    values = [0.0] * len(grid)
    _, q_left = ode_coefficients(grid[0])
    diagonal.append(-2.0 + h ** 2 * q_left)
    upper.append(2.0)

    for x in grid[1:-1]:
        p, q = ode_coefficients(x)
        lower.append(1.0 - h * p / 2.0)
        diagonal.append(-2.0 + h ** 2 * q)
        upper.append(1.0 + h * p / 2.0)

    p_right, q_right = ode_coefficients(grid[-1])
    boundary_factor = 2.0 * h + h ** 2 * p_right
    lower.append(2.0)
    diagonal.append(-2.0 + h ** 2 * q_right + boundary_factor)
    values[-1] = boundary_factor * RIGHT_VALUE
    return solve_tridiagonal(lower, diagonal, upper, values)


def print_results(name: str, order: int, grid: list[float], coarse: list[float], fine: list[float]) -> None:
    print(f"\n--- {name}, p = {order} ---")
    print(f"{'x':>8} {'y(h)':>14} {'y(h/2)':>14} {'Точное y':>14} "
          f"{'Ошибка h':>12} {'Ошибка h/2':>12} {'Рунге–Ромб.':>13}")

    max_error = 0.0
    max_estimate = 0.0
    for x, y_coarse, y_fine in zip(grid, coarse, fine[::2]):
        exact = exact_solution(x)
        coarse_error = abs(y_coarse - exact)
        fine_error = abs(y_fine - exact)
        estimate = abs(y_fine - y_coarse) / (2 ** order - 1)
        max_error = max(max_error, fine_error)
        max_estimate = max(max_estimate, estimate)
        print(f"{x:8.4f} {y_coarse:14.8f} {y_fine:14.8f} {exact:14.8f} "
              f"{coarse_error:12.4e} {fine_error:12.4e} {estimate:13.4e}")

    print(f"Максимум по общим узлам для h/2: ошибка = {max_error:.6e}, оценка = {max_estimate:.6e}")


def main() -> None:
    from ode_plots import save_solution_plot

    directory = Path(__file__).resolve().parent
    try:
        step = read_step(directory / "input4.2.txt")
        grid = make_grid(step)
        h = (RIGHT - LEFT) / (len(grid) - 1)
        fine_grid = make_grid(h / 2.0)
        shooting_coarse, shooting_fine = shooting(grid, h), shooting(fine_grid, h / 2.0)
        difference_coarse = finite_difference(grid, h)
        difference_fine = finite_difference(fine_grid, h / 2.0)
    except (OSError, ValueError, OverflowError) as error:
        raise SystemExit(f"Ошибка: {error}") from None

    print("=== Задание 4.2. Вариант № 21 ===")
    print("x*(2*x+1)*y'' + 2*(x+1)*y' - 2*y = 0 на отрезке [1, 3].")
    print("Краевые условия: y'(1) = 0, y(3) - y'(3) = 31/9.")
    print("Точное решение: y = x + 1 + 1/x.")
    print(f"Шаги сетки h = {h:g} и h/2 = {h / 2:g}.")
    print("Оценка Рунге–Ромберга |y(h/2) - y(h)| / (2^p - 1) относится к мелкой сетке.")

    print_results("Метод стрельбы с Рунге–Куттой", 4, grid, shooting_coarse, shooting_fine)
    print_results("Конечно-разностный метод", 2, grid, difference_coarse, difference_fine)

    plot_results = [
        ("Стрельба с Рунге–Куттой", shooting_coarse, shooting_fine),
        ("Конечные разности", difference_coarse, difference_fine),
    ]
    plot_path = directory / "boundary4.2.png"
    save_solution_plot("Краевая задача · вариант 21", grid, fine_grid, h, exact_solution, plot_results, plot_path)
    print(f"\nГрафик: {plot_path}")


if __name__ == "__main__":
    main()
