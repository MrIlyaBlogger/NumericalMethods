from math import isfinite
from pathlib import Path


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


def main() -> None:
    try:
        nodes, values, point = read_input(Path(__file__).with_name("input3.4.txt"))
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


if __name__ == "__main__":
    main()
