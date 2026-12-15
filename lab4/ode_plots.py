from collections.abc import Callable
from pathlib import Path


def save_solution_plot(
        title: str, grid: list[float], fine_grid: list[float], h: float,
        exact_solution: Callable[[float], float],
        results: list[tuple[str, list[float], list[float]]], path: Path
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (solution_ax, error_ax) = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    fig.suptitle(title)

    a, b = grid[0], grid[-1]
    exact_grid = [a + (b - a) * i / 500 for i in range(501)]
    solution_ax.plot(exact_grid, [exact_solution(x) for x in exact_grid],
                     color="0.2", linewidth=2.5, label="Точное решение")
    exact_fine = [exact_solution(x) for x in fine_grid]

    for (name, coarse, fine), style in zip(results, ("o-", "s--", "^:")):
        line, = solution_ax.plot(grid, coarse, style, markersize=4, markevery=max(1, len(grid) // 20),
                                 label=name)
        errors = [abs(y - exact) for y, exact in zip(fine, exact_fine)]
        error_ax.semilogy(fine_grid, [error if error > 0 else float("nan") for error in errors],
                          style, color=line.get_color(), markersize=3,
                          markevery=max(1, len(fine_grid) // 25), label=name)

    solution_ax.set(title=f"Решение при h = {h:g}", xlabel="x", ylabel="y(x)")
    error_ax.set(title=f"Погрешность при h/2 = {h / 2:g}", xlabel="x", ylabel="Абсолютная ошибка")
    for ax in (solution_ax, error_ax):
        ax.grid(alpha=0.25)
        ax.legend()

    fig.savefig(path, dpi=160)
    plt.close(fig)
