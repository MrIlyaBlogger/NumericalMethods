from bisect import bisect_right
from math import isfinite
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_input(path: Path) -> tuple[list[float], list[float], float]:
    rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 3 or len(rows[0]) < 2 or len(rows[0]) != len(rows[1]) or len(rows[2]) != 1:
        raise ValueError("Укажите узлы, значения в узлах и точку x* на трёх отдельных строках.")
    nodes, values, point = [list(map(float, row)) for row in rows]
    if not all(isfinite(value) for value in nodes + values + point):
        raise ValueError("Входные данные должны быть конечными числами.")
    if any(left >= right for left, right in zip(nodes, nodes[1:])):
        raise ValueError("Узлы должны идти в строго возрастающем порядке.")
    if not nodes[0] <= point[0] <= nodes[-1]:
        raise ValueError("Точка x* должна лежать между крайними узлами.")
    return nodes, values, point[0]


def solve_tridiagonal(diagonal: list[float], off_diagonal: list[float], rhs: list[float]) -> list[float]:
    diagonal, rhs = diagonal[:], rhs[:]
    for i, element in enumerate(off_diagonal, start=1):
        multiplier = element / diagonal[i - 1]
        diagonal[i] -= multiplier * element
        rhs[i] -= multiplier * rhs[i - 1]

    solution = [0.0] * len(diagonal)
    for i in range(len(diagonal) - 1, -1, -1):
        remaining = off_diagonal[i] * solution[i + 1] if i < len(off_diagonal) else 0.0
        solution[i] = (rhs[i] - remaining) / diagonal[i]
    return solution


def natural_cubic_spline(nodes: list[float], values: list[float]) -> list[tuple[float, float, float, float]]:
    steps = [right - left for left, right in zip(nodes, nodes[1:])]
    slopes = [(values[i + 1] - values[i]) / h for i, h in enumerate(steps)]
    diagonal = [2.0 * (left + right) for left, right in zip(steps, steps[1:])]
    rhs = [3.0 * (right - left) for left, right in zip(slopes, slopes[1:])]
    c = [0.0, *solve_tridiagonal(diagonal, steps[1:-1], rhs), 0.0]

    coefficients = []
    for i, h in enumerate(steps):
        a = values[i]
        b = slopes[i] - h * (2.0 * c[i] + c[i + 1]) / 3.0
        d = (c[i + 1] - c[i]) / (3.0 * h)
        coefficients.append((a, b, c[i], d))
    return coefficients


def evaluate_spline(
        nodes: list[float], coefficients: list[tuple[float, float, float, float]], point: float
) -> tuple[int, float]:
    if not nodes[0] <= point <= nodes[-1]:
        raise ValueError("Точка должна лежать между крайними узлами.")
    i = min(bisect_right(nodes, point) - 1, len(coefficients) - 1)
    t = point - nodes[i]
    a, b, c, d = coefficients[i]
    return i, ((d * t + c) * t + b) * t + a


def save_plot(
        nodes: list[float], values: list[float], coefficients: list[tuple[float, float, float, float]],
        point: float, value: float, path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    grid = np.linspace(nodes[0], nodes[-1], 501)
    ax.plot(grid, [evaluate_spline(nodes, coefficients, x)[1] for x in grid],
            color="tab:blue", label="Кубический сплайн")
    ax.scatter(nodes, values, color="0.25", zorder=3, label="Табличные узлы")
    ax.scatter(point, value, color="tab:orange", marker="D", zorder=4, label=f"S({point:g}) = {value:.6g}")
    ax.set(title="Натуральный кубический сплайн", xlabel="x", ylabel="y")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    directory = Path(__file__).resolve().parent
    try:
        nodes, values, point = read_input(directory / "input3.2.txt")
    except (OSError, ValueError) as error:
        raise SystemExit(f"Ошибка: {error}") from None

    coefficients = natural_cubic_spline(nodes, values)
    interval, value = evaluate_spline(nodes, coefficients, point)

    print("=== Задание 3.2. Вариант № 21 ===")
    print("Натуральный кубический сплайн: S''(x_0) = S''(x_n) = 0.")
    print("На каждом отрезке S_i(x) = a_i + b_i*t + c_i*t^2 + d_i*t^3, где t = x - x_i.")
    print(f"\n{'Отрезок':>16} {'a_i':>16} {'b_i':>16} {'c_i':>16} {'d_i':>16}")
    for i, row in enumerate(coefficients):
        bounds = f"[{nodes[i]:g}; {nodes[i + 1]:g}]"
        print(f"{bounds:>16}" + "".join(f"{number:17.10f}" for number in row))

    print(f"\nx* = {point:g} лежит на отрезке [{nodes[interval]:g}; {nodes[interval + 1]:g}].")
    print(f"S({point:g}) = {value:.12f}")
    plot_path = directory / "spline3.2.png"
    save_plot(nodes, values, coefficients, point, value, plot_path)
    print(f"График: {plot_path}")


if __name__ == "__main__":
    main()
