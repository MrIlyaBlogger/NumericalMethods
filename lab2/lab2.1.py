import argparse
from dataclasses import dataclass
import math
from pathlib import Path

EPS = 1e-6
MIN_EPS = 1e-14
MAX_ITER = 1000
A = 1.0
B = 1.5
X0 = B
BASE_DIR = Path(__file__).resolve().parent


def f(x: float) -> float:
    return 3.0 * math.sqrt(x + 1.0) - math.exp(x) - 0.5


def df(x: float) -> float:
    return 3.0 / (2.0 * math.sqrt(x + 1.0)) - math.exp(x)


def d2f(x: float) -> float:
    return -3.0 / (4.0 * (x + 1.0) ** 1.5) - math.exp(x)


def phi(x: float) -> float:
    return math.log(3.0 * math.sqrt(x + 1.0) - 0.5)


def dphi(x: float) -> float:
    s = math.sqrt(x + 1.0)
    return 3.0 / (2.0 * s * (3.0 * s - 0.5))


Q = dphi(A)
M1 = abs(df(A))


@dataclass
class Iteration:
    number: int
    x: float
    step: float
    error_bound: float
    residual: float


def validate_accuracy(eps: float) -> None:
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("Точность должна быть конечным положительным числом.")
    if eps < MIN_EPS:
        raise ValueError(f"Для вычислений float задайте точность не меньше {MIN_EPS:.0e}.")


def read_accuracy(filename: str | Path) -> float:
    data = Path(filename).read_text(encoding="utf-8").split()
    if len(data) != 1:
        raise ValueError("Файл должен содержать одно число — точность вычислений.")
    eps = float(data[0])
    validate_accuracy(eps)
    return eps


def validate_iteration(eps: float, x0: float, max_iter: int) -> None:
    validate_accuracy(eps)
    if not A <= x0 <= B:
        raise ValueError(f"Начальное приближение должно лежать на [{A}; {B}].")
    if max_iter <= 0:
        raise ValueError("Максимальное число итераций должно быть положительным.")


def simple_iteration(
        eps: float = EPS, x0: float = X0, max_iter: int = MAX_ITER
) -> tuple[float, list[Iteration]]:
    validate_iteration(eps, x0, max_iter)
    if not 0.0 < Q < 1.0 or not A <= phi(A) <= phi(B) <= B:
        raise ValueError("Не выполнены условия сходимости простых итераций.")

    x = x0
    history = []
    for k in range(1, max_iter + 1):
        x_new = phi(x)
        step = abs(x_new - x)
        error_bound = Q / (1.0 - Q) * step
        history.append(Iteration(k, x_new, step, error_bound, abs(f(x_new))))
        if x_new == x:
            raise RuntimeError("Простые итерации достигли предела точности float.")
        if error_bound <= eps:
            return x_new, history
        x = x_new

    raise RuntimeError(f"Простые итерации не сошлись за {max_iter} итераций.")


def newton_method(
        eps: float = EPS, x0: float = X0, max_iter: int = MAX_ITER
) -> tuple[float, list[Iteration]]:
    validate_iteration(eps, x0, max_iter)
    if f(x0) * d2f(x0) <= 0.0:
        raise ValueError("Для Ньютона выберите x0 с условием f(x0) * f''(x0) > 0.")

    x = x0
    history = []
    for k in range(1, max_iter + 1):
        derivative = df(x)
        if derivative == 0.0:
            raise ValueError("Нулевая производная в методе Ньютона.")
        x_new = x - f(x) / derivative
        if not A <= x_new <= B:
            raise RuntimeError("Метод Ньютона вышел за отрезок отделения корня.")
        residual = abs(f(x_new))
        error_bound = residual / M1
        history.append(Iteration(k, x_new, abs(x_new - x), error_bound, residual))
        if error_bound <= eps:
            return x_new, history
        if x_new == x:
            raise RuntimeError("Метод Ньютона достиг предела точности float.")
        x = x_new

    raise RuntimeError(f"Метод Ньютона не сошелся за {max_iter} итераций.")


def reference_root() -> float:
    a, b = A, B
    fa = f(a)
    while True:
        middle = a + (b - a) / 2.0
        if middle == a or middle == b:
            return min((a, b), key=lambda x: abs(f(x)))
        fm = f(middle)
        if fm == 0.0:
            return middle
        if fa * fm < 0.0:
            b = middle
        else:
            a, fa = middle, fm


def print_history(name: str, history: list[Iteration], reference: float) -> None:
    print(f"\n--- {name} ---")
    print(f"{'k':>3} {'x_k':>18} {'|x_k-x_(k-1)|':>16} "
          f"{'Оценка ошибки':>15} {'|f(x_k)|':>13} {'|x_k-x_опор|':>15}")
    for row in history:
        print(f"{row.number:3d} {row.x:18.12f} {row.step:16.6e} "
              f"{row.error_bound:15.6e} {row.residual:13.6e} "
              f"{abs(row.x - reference):15.6e}")
    print(f"Корень: {history[-1].x:.12f}")
    print(f"Количество итераций: {len(history)}")


def save_plots(
        results: list[tuple[str, list[Iteration]]], reference: float,
        eps: float, output_dir: Path
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nДля построения графиков установите matplotlib: "
              "python -m pip install -r lab2/requirements.txt")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    xs = [2.0 * i / 500 for i in range(501)]
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.plot(xs, [f(x) for x in xs], label=r"$3\sqrt{x+1}-e^x-0.5$")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.axvspan(A, B, color="green", alpha=0.12, label="Отрезок [1; 1.5]")
    ax.axvline(X0, color="orange", linestyle="--", label=f"Начальное x0 = {X0}")
    ax.plot(reference, 0.0, "ro", label=f"Корень ≈ {reference:.8f}")
    ax.set(xlabel="x", ylabel="f(x)", title="Уравнение № 21: графическое отделение корня")
    ax.grid(alpha=0.3)
    ax.legend()
    equation_path = output_dir / "equation2.1.png"
    fig.savefig(equation_path, dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    floor = math.ulp(reference)
    for name, history in results:
        iterations = [0] + [row.number for row in history]
        errors = [abs(X0 - reference)] + [abs(row.x - reference) for row in history]
        ax.semilogy(iterations, [max(value, floor) for value in errors], "o-", label=name)
    ax.axhline(eps, color="gray", linestyle="--", label=f"Заданная точность {eps:.0e}")
    ax.set(xlabel="Количество итераций", ylabel="|x_k − x_опор|",
           title="Убывание отклонения от опорного корня")
    ax.set_xticks(range(max(len(history) for _, history in results) + 1))
    ax.grid(which="both", alpha=0.3)
    ax.legend()
    convergence_path = output_dir / "convergence2.1.png"
    fig.savefig(convergence_path, dpi=160)
    plt.close(fig)
    print(f"\nГрафик функции: {equation_path}")
    print(f"График сходимости: {convergence_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Задание 2.1, уравнение № 21")
    parser.add_argument("--eps", type=float, help="точность вместо значения из input2.1.txt")
    parser.add_argument("--no-plots", action="store_true", help="не сохранять графики")
    args = parser.parse_args()

    try:
        eps = read_accuracy(BASE_DIR / "input2.1.txt") if args.eps is None else args.eps
        validate_accuracy(eps)
        reference = reference_root()
        print("=== Задание 2.1. Уравнение № 21 ===")
        print("3 * sqrt(x + 1) - exp(x) - 0.5 = 0; область определения: x >= -1")
        print(f"Заданная точность: {eps:.6e}")

        x_iteration, iteration_history = simple_iteration(eps)
        x_newton, newton_history = newton_method(eps)
        results = [("Метод простых итераций", iteration_history), ("Метод Ньютона", newton_history)]
        for name, history in results:
            print_history(name, history, reference)

        print("\n=== Сравнение методов ===")
        print(f"Разность найденных корней: {abs(x_iteration - x_newton):.6e}")
        print(f"Простые итерации: {len(iteration_history)}; Ньютон: {len(newton_history)}.")
        print("Простые итерации сходятся линейно: ошибка сокращается с коэффициентом не более q.")
        print("Метод Ньютона вблизи простого корня сходится квадратично.")
        print("Последний столбец таблиц показывает зависимость отклонения от числа итераций.")
        if not args.no_plots:
            save_plots(results, reference, eps, BASE_DIR)
    except (OSError, ValueError, RuntimeError, OverflowError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
