from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_input(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 2 or len(rows[0]) != len(rows[1]):
        raise ValueError("Укажите узлы и значения функции на двух отдельных строках одинаковой длины.")
    nodes, values = np.asarray(rows, dtype=float)
    if not np.all(np.isfinite(nodes)) or not np.all(np.isfinite(values)):
        raise ValueError("Узлы и значения должны быть конечными числами.")
    if len(np.unique(nodes)) < 3:
        raise ValueError("Для многочлена второй степени нужны хотя бы три различных узла.")
    return nodes, values


def least_squares(
        nodes: np.ndarray, values: np.ndarray, degree: int
) -> tuple[np.ndarray, float]:
    basis = np.vander(nodes, N=degree + 1, increasing=True)
    normal_matrix = basis.T @ basis
    right_side = basis.T @ values
    coefficients = np.linalg.solve(normal_matrix, right_side)
    residuals = values - basis @ coefficients
    return coefficients, float(residuals @ residuals)


def save_plot(
        nodes: np.ndarray, values: np.ndarray, linear: np.ndarray, quadratic: np.ndarray, path: Path
) -> None:
    order = np.argsort(nodes)
    grid = np.linspace(nodes.min(), nodes.max(), 501)

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.plot(nodes[order], values[order], "o-", color="0.28", alpha=0.75,
            label="Табличная функция", zorder=2)
    ax.plot(grid, np.polynomial.polynomial.polyval(grid, linear), linewidth=3,
            color="tab:blue", label="МНК, степень 1")
    ax.plot(grid, np.polynomial.polynomial.polyval(grid, quadratic), "--", linewidth=1.6,
            color="tab:orange", label="МНК, степень 2")
    ax.set(title="Аппроксимация методом наименьших квадратов", xlabel="x", ylabel="y")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    directory = Path(__file__).resolve().parent
    plot_path = directory / "approximation3.3.png"

    try:
        nodes, values = read_input(directory / "input3.3.txt")
        linear, linear_error = least_squares(nodes, values, 1)
        quadratic, quadratic_error = least_squares(nodes, values, 2)
        save_plot(nodes, values, linear, quadratic, plot_path)
    except (OSError, ValueError, np.linalg.LinAlgError) as error:
        raise SystemExit(f"Ошибка: {error}") from None

    print("=== Задание 3.3. Вариант № 21 ===")
    print(f"P1(x) = {linear[0]:z.10f} {linear[1]:+z.10f}*x")
    print(f"Сумма квадратов ошибок P1: {linear_error:.10f}")
    print(f"P2(x) = {quadratic[0]:z.10f} {quadratic[1]:+z.10f}*x {quadratic[2]:+z.10f}*x^2")
    print(f"Сумма квадратов ошибок P2: {quadratic_error:.10f}")
    print(f"График: {plot_path}")


if __name__ == "__main__":
    main()
