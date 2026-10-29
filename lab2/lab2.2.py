import argparse
import math
from pathlib import Path

EPS = 1e-6
MIN_EPS = 1e-14
MAX_ITER = 1000
PARAMETER = 3.0
X1_MIN, X1_MAX = 1.0, 1.2
X2_MIN, X2_MAX = 1.2, 1.4
X0 = (1.1, 1.3)
BASE_DIR = Path(__file__).resolve().parent


def f(x1: float, x2: float) -> tuple[float, float]:
    return x1 * x1 - 2.0 * math.log10(x2) - 1.0, x1 * x1 - PARAMETER * x1 * x2 + PARAMETER


def jacobian(x1: float, x2: float) -> tuple[tuple[float, float], tuple[float, float]]:
    return (2.0 * x1, -2.0 / (x2 * math.log(10.0))), (2.0 * x1 - PARAMETER * x2, -PARAMETER * x1)


def phi(x1: float, x2: float) -> tuple[float, float]:
    return math.sqrt(1.0 + 2.0 * math.log10(x2)), (x1 * x1 + PARAMETER) / (PARAMETER * x1)


Q1 = 1.0 / (math.log(10.0) * X2_MIN * math.sqrt(1.0 + 2.0 * math.log10(X2_MIN)))
Q2 = max(abs(1.0 / PARAMETER - 1.0 / x ** 2) for x in (X1_MIN, X1_MAX))
Q = max(Q1, Q2)


def norm(vector: tuple[float, float]) -> float:
    return max(abs(value) for value in vector)


def distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    return norm((first[0] - second[0], first[1] - second[1]))


def in_region(point: tuple[float, float]) -> bool:
    return X1_MIN <= point[0] <= X1_MAX and X2_MIN <= point[1] <= X2_MAX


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


def validate_iteration(eps: float, x0: tuple[float, float], max_iter: int) -> None:
    validate_accuracy(eps)
    if not in_region(x0):
        raise ValueError("Начальное приближение должно лежать в [1; 1.2] × [1.2; 1.4].")
    if max_iter <= 0:
        raise ValueError("Максимальное число итераций должно быть положительным.")


def check_convergence() -> None:
    if not 0.0 < Q < 1.0:
        raise ValueError("Не выполнено условие сжатия отображения phi.")
    for x1 in (X1_MIN, X1_MAX):
        for x2 in (X2_MIN, X2_MAX):
            if not in_region(phi(x1, x2)):
                raise ValueError("Отображение phi не сохраняет область итераций.")


def simple_iteration(eps: float = EPS, x0: tuple[float, float] = X0, max_iter: int = MAX_ITER):
    validate_iteration(eps, x0, max_iter)
    check_convergence()
    point = x0
    history = []
    for k in range(1, max_iter + 1):
        new_point = phi(*point)
        step = distance(new_point, point)
        error_bound = Q / (1.0 - Q) * step
        history.append((k, *new_point, step, error_bound, norm(f(*new_point))))
        if new_point == point:
            raise RuntimeError("Простые итерации достигли предела точности float.")
        if error_bound <= eps:
            return new_point, history
        point = new_point
    raise RuntimeError(f"Простые итерации не сошлись за {max_iter} итераций.")


def newton_method(eps: float = EPS, x0: tuple[float, float] = X0, max_iter: int = MAX_ITER):
    validate_iteration(eps, x0, max_iter)
    check_convergence()
    point = x0
    history = []
    for k in range(1, max_iter + 1):
        f1, f2 = f(*point)
        (j11, j12), (j21, j22) = jacobian(*point)
        determinant = j11 * j22 - j12 * j21
        if abs(determinant) <= 1e-15:
            raise ValueError("Вырожденная матрица Якоби в методе Ньютона.")
        delta1 = (-f1 * j22 + j12 * f2) / determinant
        delta2 = (-j11 * f2 + f1 * j21) / determinant
        new_point = point[0] + delta1, point[1] + delta2
        if not in_region(new_point):
            raise RuntimeError("Метод Ньютона вышел за область отделения решения.")
        step = distance(new_point, point)
        error_bound = distance(phi(*new_point), new_point) / (1.0 - Q)
        history.append((k, *new_point, step, error_bound, norm(f(*new_point))))
        if error_bound <= eps:
            return new_point, history
        if new_point == point:
            raise RuntimeError("Метод Ньютона достиг предела точности float.")
        point = new_point
    raise RuntimeError(f"Метод Ньютона не сошелся за {max_iter} итераций.")


def reference_solution() -> tuple[float, float]:
    def reduced(x1):
        x2 = (x1 * x1 + PARAMETER) / (PARAMETER * x1)
        return f(x1, x2)[0]

    a, b = X1_MIN, X1_MAX
    fa = reduced(a)
    while True:
        middle = a + (b - a) / 2.0
        if middle == a or middle == b:
            x1 = min((a, b), key=lambda x: abs(reduced(x)))
            break
        fm = reduced(middle)
        if fm == 0.0:
            x1 = middle
            break
        if fa * fm < 0.0:
            b = middle
        else:
            a, fa = middle, fm
    return x1, (x1 * x1 + PARAMETER) / (PARAMETER * x1)


def print_history(name: str, history: list, reference: tuple[float, float]) -> None:
    print(f"\n--- {name} ---")
    print(f"{'k':>3} {'x1':>16} {'x2':>16} {'Норма шага':>13} "
          f"{'Оценка ошибки':>15} {'Невязка':>13} {'Ошибка к опор.':>15}")
    for k, x1, x2, step, error_bound, residual in history:
        error = distance((x1, x2), reference)
        print(f"{k:3d} {x1:16.12f} {x2:16.12f} {step:13.5e} "
              f"{error_bound:15.5e} {residual:13.5e} {error:15.5e}")
    print(f"Решение: x1 = {history[-1][1]:.12f}, x2 = {history[-1][2]:.12f}")
    print(f"Количество итераций: {len(history)}")


def save_plots(results: list, reference: tuple[float, float], eps: float, output_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        from matplotlib.ticker import MaxNLocator
    except ImportError:
        print("\nДля построения графиков установите matplotlib: "
              "python -m pip install -r lab2/requirements.txt")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    xs = [0.8 + 0.6 * i / 500 for i in range(501)]
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.plot(xs, [10.0 ** ((x * x - 1.0) / 2.0) for x in xs], label=r"$x_2=10^{(x_1^2-1)/2}$")
    ax.plot(xs, [(x * x + PARAMETER) / (PARAMETER * x) for x in xs], label=r"$x_2=(x_1^2+3)/(3x_1)$")
    ax.add_patch(Rectangle((X1_MIN, X2_MIN), X1_MAX - X1_MIN, X2_MAX - X2_MIN,
                           facecolor="green", edgecolor="green", alpha=0.15, label="Область сходимости"))
    ax.plot(*X0, "kx", markersize=9, label="Начальное приближение (1.1; 1.3)")
    ax.plot(*reference, "ro", label=f"Решение ({reference[0]:.6f}; {reference[1]:.6f})")
    ax.set(xlabel="x1", ylabel="x2", title="Вариант № 21: графическое отделение решения")
    ax.grid(alpha=0.3)
    ax.legend()
    system_path = output_dir / "system2.2.png"
    fig.savefig(system_path, dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    floor = max(math.ulp(value) for value in reference)
    for name, history in results:
        iterations = [0] + [row[0] for row in history]
        errors = [distance(X0, reference)] + [distance((row[1], row[2]), reference) for row in history]
        ax.semilogy(iterations, [max(error, floor) for error in errors], "o-", label=name)
    ax.axhline(eps, color="gray", linestyle="--", label=f"Заданная точность {eps:.0e}")
    ax.set(xlabel="Количество итераций", ylabel="Норма отклонения от опорного решения",
           title="Сходимость методов решения системы")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(which="both", alpha=0.3)
    ax.legend()
    convergence_path = output_dir / "convergence2.2.png"
    fig.savefig(convergence_path, dpi=160)
    plt.close(fig)
    print(f"\nГрафик системы: {system_path}")
    print(f"График сходимости: {convergence_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Задание 2.2, вариант № 21")
    parser.add_argument("--eps", type=float, help="точность вместо значения из input2.2.txt")
    parser.add_argument("--no-plots", action="store_true", help="не сохранять графики")
    args = parser.parse_args()

    try:
        eps = read_accuracy(BASE_DIR / "input2.2.txt") if args.eps is None else args.eps
        validate_accuracy(eps)
        check_convergence()
        reference = reference_solution()
        print("=== Задание 2.2. Вариант № 21, a = 3 ===")
        print("x1^2 - 2 * lg(x2) - 1 = 0")
        print("x1^2 - 3 * x1 * x2 + 3 = 0; x2 > 0")
        print(f"Заданная точность: {eps:.6e}")
        print(f"Опорное решение (бисекция): ({reference[0]:.15f}; {reference[1]:.15f}).")

        point_iteration, history_iteration = simple_iteration(eps)
        point_newton, history_newton = newton_method(eps)
        results = [("Метод простых итераций", history_iteration), ("Метод Ньютона", history_newton)]
        for name, history in results:
            print_history(name, history, reference)

        print("\n=== Сравнение методов ===")
        print(f"Разность решений в максимальной норме: {distance(point_iteration, point_newton):.6e}")
        print(f"Простые итерации: {len(history_iteration)}; Ньютон: {len(history_newton)}.")
        print("Простые итерации сходятся линейно, Ньютон вблизи решения — квадратично.")
        print("Последний столбец таблиц показывает отклонение от опорного решения по итерациям.")
        if not args.no_plots:
            save_plots(results, reference, eps, BASE_DIR)
    except (OSError, ValueError, RuntimeError, OverflowError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
