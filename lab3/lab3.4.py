from math import isfinite
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_input(path: Path) -> tuple[list[float], list[float], float]:
    rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 3 or len(rows[0]) < 3 or len(rows[0]) != len(rows[1]) or len(rows[2]) != 1:
        raise ValueError("Укажите узлы, значения в узлах и точку x* на трёх отдельных строках.")
    nodes, values, (point,) = [list(map(float, row)) for row in rows]
    if not all(isfinite(value) for value in [*nodes, *values, point]):
        raise ValueError("Входные данные должны быть конечными числами.")
    if any(left >= right for left, right in zip(nodes, nodes[1:])):
        raise ValueError("Узлы должны идти в строго возрастающем порядке.")
    if point not in nodes[1:-1]:
        raise ValueError("Точка x* должна совпадать с одним из внутренних узлов.")
    return nodes, values, point


def differentiate(
        nodes: list[float], values: list[float], i: int
) -> tuple[float, float, float, float]:
    left_step = nodes[i] - nodes[i - 1]
    right_step = nodes[i + 1] - nodes[i]
    left_slope = (values[i] - values[i - 1]) / left_step
    right_slope = (values[i + 1] - values[i]) / right_step
    span = left_step + right_step
    first = (right_step * left_slope + left_step * right_slope) / span
    second = 2.0 * (right_slope - left_slope) / span
    return left_slope, right_slope, first, second


def save_plot(
        nodes: list[float], values: list[float], i: int, first: float, second: float, path: Path
) -> None:
    point = nodes[i]
    grid = np.linspace(nodes[i - 1], nodes[i + 1], 301)
    t = grid - point
    tangent = values[i] + first * t
    quadratic = tangent + second * t ** 2 / 2.0

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.scatter(nodes, values, facecolors="none", edgecolors="0.3", zorder=3, label="Табличные точки")
    ax.plot(grid, quadratic, color="tab:blue", label="Парабола по трём узлам")
    ax.plot(grid, tangent, "--", color="tab:orange", label=f"Касательная, наклон {first:.6g}")
    ax.scatter(nodes[i - 1:i + 2], values[i - 1:i + 2], color="tab:blue", zorder=4, label="Выбранные узлы")
    ax.scatter(point, values[i], color="tab:orange", marker="D", zorder=5, label=f"x* = {point:g}")
    ax.set(title=f"Численное дифференцирование: f″({point:g}) ≈ {second:.6g}", xlabel="x", ylabel="y")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    directory = Path(__file__).resolve().parent
    try:
        nodes, values, point = read_input(directory / "input3.4.txt")
    except (OSError, ValueError) as error:
        raise SystemExit(f"Ошибка: {error}") from None

    i = nodes.index(point)
    left_slope, right_slope, first, second = differentiate(nodes, values, i)

    print("=== Задание 3.4. Вариант № 21 ===")
    print(f"Точка x* = {point:g}")
    print(f"Узлы для дифференцирования: {nodes[i - 1]:g}, {nodes[i]:g}, {nodes[i + 1]:g}")
    print(f"Левая разностная оценка f'(x*): {left_slope:.10f}")
    print(f"Правая разностная оценка f'(x*): {right_slope:.10f}")
    print(f"Первая производная  f'({point:g})  ≈ {first:.10f}")
    print(f"Вторая производная  f''({point:g}) ≈ {second:.10f}")
    plot_path = directory / "differentiation3.4.png"
    save_plot(nodes, values, i, first, second, plot_path)
    print(f"График: {plot_path}")


if __name__ == "__main__":
    main()
