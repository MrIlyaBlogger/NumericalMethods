from math import atan, fsum, isfinite, prod
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes


def f(x: float) -> float:
    return atan(x) + x


def read_input(path: Path) -> tuple[list[float], list[float], float]:
    rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [len(row) for row in rows] != [4, 4, 1]:
        raise ValueError("Укажите четыре узла для пункта а), четыре для б) и точку x* на отдельных строках.")
    nodes_a, nodes_b, point = [list(map(float, row)) for row in rows]
    if not all(isfinite(x) for x in nodes_a + nodes_b + point):
        raise ValueError("Узлы и точка x* должны быть конечными числами.")
    if len(set(nodes_a)) != 4 or len(set(nodes_b)) != 4:
        raise ValueError("В каждом наборе все узлы должны быть различны.")
    return nodes_a, nodes_b, point[0]


def lagrange_coefficients(nodes: list[float], values: list[float]) -> list[float]:
    return [
        y / prod(x - node for j, node in enumerate(nodes) if j != i)
        for i, (x, y) in enumerate(zip(nodes, values))
    ]


def evaluate_lagrange(nodes: list[float], coefficients: list[float], x: float) -> float:
    return fsum(
        coefficient * prod(x - node for j, node in enumerate(nodes) if j != i)
        for i, coefficient in enumerate(coefficients)
    )


def divided_differences(nodes: list[float], values: list[float]) -> list[list[float]]:
    columns = [values[:]]
    for order in range(1, len(nodes)):
        previous = columns[-1]
        column = [
            (previous[i + 1] - previous[i]) / (nodes[i + order] - nodes[i])
            for i in range(len(nodes) - order)
        ]
        columns.append(column)
    return columns


def evaluate_newton(nodes: list[float], coefficients: list[float], x: float) -> float:
    value = coefficients[-1]
    for i in range(len(coefficients) - 2, -1, -1):
        value = coefficients[i] + (x - nodes[i]) * value
    return value


def format_polynomial(terms: list[tuple[float, list[float]]]) -> str:
    parts = []
    for coefficient, roots in terms:
        if coefficient == 0.0:
            continue
        factors = "".join(f"(x {'+' if root < 0 else '-'} {abs(root):g})" if root else "x" for root in roots)
        term = f"{abs(coefficient):.12g}{factors}"
        if parts:
            parts.append((" + " if coefficient > 0 else " - ") + term)
        else:
            parts.append(("-" if coefficient < 0 else "") + term)
    return "".join(parts) or "0"


def solve_case(label: str, nodes: list[float], point: float, ax: Axes | None = None) -> None:
    values = [f(x) for x in nodes]
    lagrange = lagrange_coefficients(nodes, values)
    differences = divided_differences(nodes, values)
    newton = [column[0] for column in differences]

    print(f"\n--- Пункт {label}) ---")
    headers = ["x_i", "f(x_i)"] + [f"Порядок {k}" for k in range(1, len(nodes))]
    print("".join(f"{header:>18}" for header in headers))
    for i, node in enumerate(nodes):
        row = [column[i] for column in differences if i < len(column)]
        print(f"{node:18g}" + "".join(f"{value:18.10f}" for value in row))

    lagrange_terms = [(coefficient, nodes[:i] + nodes[i + 1:]) for i, coefficient in enumerate(lagrange)]
    newton_terms = [(coefficient, nodes[:i]) for i, coefficient in enumerate(newton)]
    print(f"\nМногочлен Лагранжа L(x) = {format_polynomial(lagrange_terms)}")
    print(f"Многочлен Ньютона   N(x) = {format_polynomial(newton_terms)}")

    true_value = f(point)
    lagrange_value = evaluate_lagrange(nodes, lagrange, point)
    newton_value = evaluate_newton(nodes, newton, point)
    print(f"\nf(x*) = {true_value:.12f}")
    print(f"L(x*) = {lagrange_value:.12f}, |f(x*) - L(x*)| = {abs(true_value - lagrange_value):.12e}")
    print(f"N(x*) = {newton_value:.12f}, |f(x*) - N(x*)| = {abs(true_value - newton_value):.12e}")
    print(f"Разность форм в точке x*: {abs(lagrange_value - newton_value):.3e}")

    if ax is not None:
        grid = np.linspace(min(*nodes, point), max(*nodes, point), 501)
        ax.plot(grid, [f(x) for x in grid], color="0.25", label="Исходная функция")
        ax.plot(grid, [evaluate_lagrange(nodes, lagrange, x) for x in grid],
                color="tab:blue", linewidth=2.5, label="Лагранж")
        ax.plot(grid, [evaluate_newton(nodes, newton, x) for x in grid],
                "--", color="tab:orange", label="Ньютон")
        ax.scatter(nodes, values, color="0.25", zorder=3, label="Узлы")
        ax.axvline(point, color="0.45", linestyle=":", label=f"x* = {point:g}")
        ax.set(title=f"Набор {label}", xlabel="x", ylabel="y")
        ax.grid(alpha=0.25)
        ax.legend()


def main() -> None:
    directory = Path(__file__).resolve().parent
    try:
        nodes_a, nodes_b, point = read_input(directory / "input3.1.txt")
    except (OSError, ValueError) as error:
        raise SystemExit(f"Ошибка: {error}") from None

    print("=== Задание 3.1. Вариант № 21 ===")
    print(f"f(x) = arctg(x) + x, x* = {point:g}")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, constrained_layout=True)
    fig.suptitle("Интерполяция Лагранжа и Ньютона")
    solve_case("а", nodes_a, point, axes[0])
    solve_case("б", nodes_b, point, axes[1])
    plot_path = directory / "interpolation3.1.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    print(f"\nГрафик: {plot_path}")


if __name__ == "__main__":
    main()
