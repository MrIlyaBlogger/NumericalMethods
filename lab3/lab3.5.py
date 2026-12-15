from math import atan, fsum, isclose, isfinite, sqrt
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes


def f(x: float) -> float:
    return sqrt(x) / (1.0 + 2.0 * x) ** 2


def antiderivative(x: float) -> float:
    return atan(sqrt(2.0 * x)) / (2.0 * sqrt(2.0)) - sqrt(x) / (2.0 * (1.0 + 2.0 * x))


def read_input(path: Path) -> tuple[float, float, float, float]:
    rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [len(row) for row in rows] != [2, 2]:
        raise ValueError("Укажите границы интегрирования на первой строке и два шага на второй.")
    (a, b), (h1, h2) = [list(map(float, row)) for row in rows]
    if not all(isfinite(value) for value in (a, b, h1, h2)):
        raise ValueError("Границы и шаги должны быть конечными числами.")
    if not 0.0 < a < b:
        raise ValueError("Для оценки с заданными порядками точности нужны границы 0 < a < b.")
    if not 0.0 < h2 < h1:
        raise ValueError("Шаги должны удовлетворять условию 0 < h2 < h1.")
    return a, b, h1, h2


def subinterval_count(a: float, b: float, step: float) -> int:
    count = (b - a) / step
    n = round(count)
    if n < 1 or not isclose(count, n, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"Шаг {step:g} должен делить отрезок на целое число частей.")
    if n % 2:
        raise ValueError(f"При шаге {step:g} для метода Симпсона нужно чётное число частей.")
    return n


def midpoint_rectangles(a: float, h: float, n: int) -> float:
    return h * fsum(f(a + (i + 0.5) * h) for i in range(n))


def trapezoids(a: float, b: float, h: float, n: int) -> float:
    interior = fsum(f(a + i * h) for i in range(1, n))
    return h * ((f(a) + f(b)) / 2.0 + interior)


def simpson(a: float, b: float, h: float, n: int) -> float:
    odd = fsum(f(a + i * h) for i in range(1, n, 2))
    even = fsum(f(a + i * h) for i in range(2, n, 2))
    return h / 3.0 * (f(a) + 4.0 * odd + 2.0 * even + f(b))


def runge_romberg(coarse: float, fine: float, step_ratio: float, order: int) -> tuple[float, float]:
    correction = (fine - coarse) / (step_ratio ** order - 1.0)
    return fine + correction, abs(correction)


def plot_quadratures(axes: list[Axes], a: float, b: float, h: float, n: int) -> None:
    nodes = np.linspace(a, b, n + 1)
    values = np.array([f(x) for x in nodes])
    midpoints = (nodes[:-1] + nodes[1:]) / 2.0
    heights = [f(x) for x in midpoints]

    grid = np.linspace(a, b, 601)
    boundary_indices = np.minimum(np.searchsorted(nodes[2::2], grid, side="right") * 2, n - 2)
    t = (grid - nodes[boundary_indices + 1]) / h
    left = values[boundary_indices]
    middle = values[boundary_indices + 1]
    right = values[boundary_indices + 2]
    quadratic = middle + (right - left) * t / 2.0 + (left - 2.0 * middle + right) * t ** 2 / 2.0

    axes[0].stairs(heights, nodes, fill=True, color="tab:blue", alpha=0.2)
    axes[0].stairs(heights, nodes, color="tab:blue")
    axes[0].scatter(midpoints, heights, color="tab:blue", s=18, zorder=3)
    axes[1].fill_between(nodes, values, color="tab:blue", alpha=0.2)
    axes[1].plot(nodes, values, "o-", color="tab:blue", markersize=4)
    axes[2].fill_between(grid, quadratic, color="tab:blue", alpha=0.2)
    axes[2].plot(grid, quadratic, color="tab:blue")
    axes[2].scatter(nodes, values, color="tab:blue", s=18, zorder=3)

    curve = [f(x) for x in grid]
    for ax in axes:
        ax.plot(grid, curve, "--", color="0.25", label="Исходная функция")
        ax.set_ylim(bottom=0)
        ax.set_xlabel("x")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(f"f(x), h = {h:g}")


def save_plot(a: float, b: float, h1: float, h2: float, n1: int, n2: int, path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True, constrained_layout=True)
    fig.suptitle("Численное интегрирование")
    for ax, title in zip(axes[0], ("Средние прямоугольники", "Трапеции", "Симпсон")):
        ax.set_title(title)
    plot_quadratures(list(axes[0]), a, b, h1, n1)
    plot_quadratures(list(axes[1]), a, b, h2, n2)
    axes[0, 0].legend(loc="upper right")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    directory = Path(__file__).resolve().parent
    try:
        a, b, h1, h2 = read_input(directory / "input3.5.txt")
        n1, n2 = subinterval_count(a, b, h1), subinterval_count(a, b, h2)
    except (OSError, ValueError, OverflowError) as error:
        raise SystemExit(f"Ошибка: {error}") from None

    h1, h2 = (b - a) / n1, (b - a) / n2
    exact = antiderivative(b) - antiderivative(a)
    results = [
        ("Средние прямоугольники", 2, midpoint_rectangles(a, h1, n1), midpoint_rectangles(a, h2, n2)),
        ("Трапеции", 2, trapezoids(a, b, h1, n1), trapezoids(a, b, h2, n2)),
        ("Симпсон", 4, simpson(a, b, h1, n1), simpson(a, b, h2, n2)),
    ]

    print("=== Задание 3.5. Вариант № 21 ===")
    print(f"f(x) = sqrt(x) / (1 + 2*x)^2, отрезок от {a:g} до {b:g}")
    print(f"h1 = {h1:g}, n1 = {n1}; h2 = {h2:g}, n2 = {n2}")
    print(f"Значение по первообразной: {exact:.12f}")
    print(f"\n{'Метод':<24} {'p':>2} {'I(h1)':>15} {'I(h2)':>15} "
          f"{'Уточнённое I':>15} {'Оценка Р–Р':>13} {'|I − I(h2)|':>13} {'Ошибка после':>13}")
    for name, order, coarse, fine in results:
        refined, estimate = runge_romberg(coarse, fine, h1 / h2, order)
        print(f"{name:<24} {order:2d} {coarse:15.12f} {fine:15.12f} {refined:15.12f} "
              f"{estimate:13.6e} {abs(exact - fine):13.6e} {abs(exact - refined):13.6e}")
    print("\nОценка Р–Р относится к результату на мелкой сетке h2.")
    plot_path = directory / "integration3.5.png"
    save_plot(a, b, h1, h2, n1, n2, plot_path)
    print(f"График: {plot_path}")


if __name__ == "__main__":
    main()
