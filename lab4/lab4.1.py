from math import isclose, isfinite
from pathlib import Path

A, B = 1.0, 2.0
INITIAL = (2.0, 1.0)
State = tuple[float, float]


def read_step(path: Path) -> float:
    values = path.read_text(encoding="utf-8").split()
    if len(values) != 1:
        raise ValueError("Укажите один шаг сетки h.")
    step = float(values[0])
    if not isfinite(step) or step <= 0.0:
        raise ValueError("Шаг h должен быть конечным положительным числом.")
    return step


def make_grid(step: float) -> list[float]:
    count = (B - A) / step
    n = round(count)
    if not isclose(count, n, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("Шаг h должен делить отрезок [1, 2] на целое число частей.")
    if n < 4:
        raise ValueError("Для метода Адамса нужны как минимум четыре шага.")
    return [A + (B - A) * i / n for i in range(n + 1)]


def rhs(x: float, state: State) -> State:
    y, z = state
    return z, 12.0 * y / x ** 2


def exact_solution(x: float) -> float:
    return x ** 4 + x ** -3


def advance(state: State, slope: State, step: float) -> State:
    return state[0] + step * slope[0], state[1] + step * slope[1]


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


def euler(grid: list[float], h: float) -> list[State]:
    states = [INITIAL]
    for x in grid[:-1]:
        states.append(advance(states[-1], rhs(x, states[-1]), h))
    return states


def runge_kutta(grid: list[float], h: float) -> list[State]:
    states = [INITIAL]
    for x in grid[:-1]:
        states.append(rk4_step(x, states[-1], h))
    return states


def adams_bashforth(grid: list[float], h: float) -> list[State]:
    states = runge_kutta(grid[:4], h)
    slopes = [rhs(x, state) for x, state in zip(grid, states)]
    for i in range(3, len(grid) - 1):
        y, z = (
            value + h / 24.0 * (55.0 * f0 - 59.0 * f1 + 37.0 * f2 - 9.0 * f3)
            for value, f0, f1, f2, f3 in zip(
                states[i], slopes[i], slopes[i - 1], slopes[i - 2], slopes[i - 3]
            )
        )
        state = y, z
        states.append(state)
        slopes.append(rhs(grid[i + 1], state))
    return states


def print_results(
        name: str, order: int, grid: list[float], coarse: list[State], fine: list[State]
) -> None:
    print(f"\n--- {name}, p = {order} ---")
    print(f"{'x':>8} {'y(h)':>14} {'y(h/2)':>14} {'Точное y':>14} "
          f"{'Ошибка h':>12} {'Ошибка h/2':>12} {'Рунге–Ромб.':>13}")

    max_error = 0.0
    max_estimate = 0.0
    for x, (y_coarse, _), (y_fine, _) in zip(grid, coarse, fine[::2]):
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
        step = read_step(directory / "input4.1.txt")
        grid = make_grid(step)
        h = (B - A) / (len(grid) - 1)
        fine_grid = make_grid(h / 2.0)
    except (OSError, ValueError, OverflowError) as error:
        raise SystemExit(f"Ошибка: {error}") from None

    print("=== Задание 4.1. Вариант № 21 ===")
    print("x^2*y'' - 12*y = 0, y(1) = 2, y'(1) = 1, отрезок [1, 2].")
    print("Точное решение: y = x^4 + x^(-3).")
    print(f"Шаги сетки h = {h:g} и h/2 = {h / 2:g}.")
    print("Оценка Рунге–Ромберга |y(h/2) - y(h)| / (2^p - 1) относится к мелкой сетке.")

    methods = [
        ("Эйлер", 1, euler),
        ("Рунге–Кутта", 4, runge_kutta),
        ("Адамс–Башфорт", 4, adams_bashforth),
    ]
    plot_results = []
    for name, order, method in methods:
        coarse = method(grid, h)
        fine = method(fine_grid, h / 2.0)
        print_results(name, order, grid, coarse, fine)
        plot_results.append((name, [y for y, _ in coarse], [y for y, _ in fine]))

    plot_path = directory / "cauchy4.1.png"
    save_solution_plot("Задача Коши · вариант 21", grid, fine_grid, h, exact_solution, plot_results, plot_path)
    print(f"\nГрафик: {plot_path}")


if __name__ == "__main__":
    main()
