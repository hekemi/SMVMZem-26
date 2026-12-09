"""Численное решение двух задач расчетной работы, вариант 20.

Запуск: python3 variant20.py
Для базового расчета используются только модули стандартной библиотеки Python.
Matplotlib нужен только при сохранении или интерактивном показе PNG-графиков.
"""

from __future__ import annotations

import csv
import argparse
import math
from pathlib import Path


def solve_dense(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Решить плотную систему линейных уравнений методом Гаусса."""
    n = len(rhs)
    # Создаем расширенную матрицу, не изменяя исходные данные.
    a = [row[:] + [value] for row, value in zip(matrix, rhs)]

    for column in range(n):
        # Выбираем главный элемент столбца для устойчивости исключения.
        pivot = max(range(column, n), key=lambda row: abs(a[row][column]))
        if abs(a[pivot][column]) < 1e-14:
            raise ArithmeticError("Система линейных уравнений вырождена.")
        a[column], a[pivot] = a[pivot], a[column]

        # Прямой ход метода Гаусса.
        for row in range(column + 1, n):
            factor = a[row][column] / a[column][column]
            for j in range(column, n + 1):
                a[row][j] -= factor * a[column][j]

    # Обратная подстановка.
    solution = [0.0] * n
    for row in range(n - 1, -1, -1):
        solution[row] = (
            a[row][n]
            - sum(a[row][j] * solution[j] for j in range(row + 1, n))
        ) / a[row][row]
    return solution


def solve_tridiagonal(
    lower: list[float], diagonal: list[float], upper: list[float], rhs: list[float]
) -> list[float]:
    """Решить трехдиагональную систему методом прогонки."""
    n = len(diagonal)
    c = upper[:]
    d = rhs[:]
    b = diagonal[:]

    # Прямой ход прогонки.
    for i in range(1, n):
        if abs(b[i - 1]) < 1e-14:
            raise ArithmeticError("Нулевой ведущий элемент в системе прогонки.")
        factor = lower[i] / b[i - 1]
        b[i] -= factor * c[i - 1]
        d[i] -= factor * d[i - 1]

    if abs(b[-1]) < 1e-14:
        raise ArithmeticError("Нулевой ведущий элемент в системе прогонки.")
    # Обратный ход прогонки.
    result = [0.0] * n
    result[-1] = d[-1] / b[-1]
    for i in range(n - 2, -1, -1):
        result[i] = (d[i] - c[i] * result[i + 1]) / b[i]
    return result


def solve_ode_finite_differences(elements: int) -> tuple[list[float], list[float]]:
    """Решить ОДУ разностным методом на равномерной сетке."""
    x_left, x_right = 0.7, 1.0
    h = (x_right - x_left) / elements
    x = [x_left + i * h for i in range(elements + 1)]
    matrix = [[0.0] * (elements + 1) for _ in range(elements + 1)]
    rhs = [0.0] * (elements + 1)

    # Первое граничное условие: y(0.7)=0.
    matrix[0][0] = 1.0
    for i in range(1, elements):
        xi = x[i]
        p = 1.0 / xi
        q = -2.0 / (xi * xi)
        matrix[i][i - 1] = 1.0 / h**2 - p / (2.0 * h)
        matrix[i][i] = -2.0 / h**2 + q
        matrix[i][i + 1] = 1.0 / h**2 + p / (2.0 * h)
        rhs[i] = xi

    # Условие -y'(1)+0.5y(1)=1; производная задана второй разностью назад.
    matrix[-1][-1] = -3.0 / (2.0 * h) + 0.5
    matrix[-1][-2] = 4.0 / (2.0 * h)
    matrix[-1][-3] = -1.0 / (2.0 * h)
    rhs[-1] = 1.0

    return x, solve_dense(matrix, rhs)


def solve_ode_finite_elements(elements: int) -> tuple[list[float], list[float]]:
    """Решить ОДУ методом Галеркина с линейными конечными элементами."""
    x_left, x_right = 0.7, 1.0
    h = (x_right - x_left) / elements
    x = [x_left + i * h for i in range(elements + 1)]
    matrix = [[0.0] * (elements + 1) for _ in range(elements + 1)]
    rhs = [0.0] * (elements + 1)
    # Две точки Гаусса обеспечивают точное интегрирование полиномов до третьей степени.
    gauss_points = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))

    for element in range(elements):
        # Глобальный интервал разбивается на два базисных вклада.
        left, right = x[element], x[element + 1]
        jacobian = h / 2.0
        shape_derivatives = (-1.0 / h, 1.0 / h)

        for point in gauss_points:
            # В каждой точке Гаусса пересчитываются координата и линейные формы.
            xi = (left + right) / 2.0 + jacobian * point
            shape = ((right - xi) / h, (xi - left) / h)
            p = 1.0 / xi
            q = -2.0 / (xi * xi)
            source = xi

            for local_i, global_i in enumerate((element, element + 1)):
                rhs[global_i] += source * shape[local_i] * jacobian
                for local_j, global_j in enumerate((element, element + 1)):
                    contribution = (
                        -shape_derivatives[local_i] * shape_derivatives[local_j]
                        + p * shape_derivatives[local_j] * shape[local_i]
                        + q * shape[local_j] * shape[local_i]
                    )
                    matrix[global_i][global_j] += contribution * jacobian

    # Робиново условие дает граничный вклад y'(1)*v(1)=(0.5y(1)-1)*v(1).
    matrix[-1][-1] += 0.5
    rhs[-1] += 1.0

    # Учитываем первое условие Дирихле y(0.7)=0.
    matrix[0] = [0.0] * (elements + 1)
    matrix[0][0] = 1.0
    rhs[0] = 0.0
    for row in range(1, elements + 1):
        rhs[row] -= matrix[row][0] * 0.0
        matrix[row][0] = 0.0

    return x, solve_dense(matrix, rhs)


def solve_ode_analytical(x: list[float]) -> list[float]:
    """Построить неизменное точное решение ОДУ по коэффициентам варианта 20."""
    exponent = math.sqrt(2.0)
    left = 0.7
    matrix = [
        [left**exponent, left**(-exponent)],
        [0.5 - exponent, 0.5 + exponent],
    ]
    # Частное решение y_p=x^3/7.
    rhs = [-left**3.0 / 7.0, 19.0 / 14.0]
    constants = solve_dense(matrix, rhs)
    return [
        constants[0] * xi**exponent
        + constants[1] * xi**(-exponent)
        + xi**3.0 / 7.0
        for xi in x
    ]


def solve_heat_equation(
    spatial_steps: int = 50,
    time_steps: int = 1000,
    save_history: bool = False,
) -> tuple[list[float], list[float], list[float]] | tuple[
    list[float], list[float], list[float], list[list[float]]
]:
    """Решить параболическое уравнение неявной схемой backward Euler."""
    # Коэффициенты и геометрические параметры берутся напрямую из варианта 20.
    a_squared = 0.5
    b, c = 0.1, 0.2
    length, final_time = 0.5, 10.0
    alpha, beta = -0.1, 1.0
    h = length / spatial_steps
    tau = final_time / time_steps
    x = [i * h for i in range(spatial_steps + 1)]
    times = [k * tau for k in range(time_steps + 1)]
    values = [1.0 - xi / length for xi in x]
    # История сохраняется только по запросу режима построения графика.
    history: list[list[float]] = [values[:]] if save_history else []

    # Первой строкой задается условие alpha*u_x(0,t)+beta*u(0,t)=cos(t/tкон).
    # Производную на левой границе аппроксимируем прямой разностью первого порядка.
    lower = [0.0] * (spatial_steps + 1)
    diagonal = [0.0] * (spatial_steps + 1)
    upper = [0.0] * (spatial_steps + 1)
    diagonal[0] = beta - alpha / h
    upper[0] = alpha / h

    # Коэффициенты разностного оператора для диффузии и конвекции.
    diffusion = a_squared / h**2
    convection = b / (2.0 * h)
    diagonal[1:spatial_steps] = [1.0 + 2.0 * tau * diffusion - tau * c] * (
        spatial_steps - 1
    )
    lower[1:spatial_steps] = [
        -tau * (diffusion - convection)
    ] * (spatial_steps - 1)
    upper[1:spatial_steps] = [
        -tau * (diffusion + convection)
    ] * (spatial_steps - 1)
    diagonal[-1] = 1.0

    for k in range(1, time_steps + 1):
        # Новый временной слой считается целиком, без явного пересчета соседних точек.
        current_time = times[k]
        rhs = [0.0] * (spatial_steps + 1)
        rhs[0] = math.cos(current_time / final_time)

        # Правая часть неявной схемы; источник берется на новом временном слое.
        for i in range(1, spatial_steps):
            forcing = 2.0 * math.exp(-x[i] / length - current_time / final_time)
            rhs[i] = values[i] + tau * forcing

        # На правой границе задано значение u(L,t)=exp(-t/tкон).
        right_boundary = math.exp(-current_time / final_time)
        rhs[spatial_steps - 1] -= upper[spatial_steps - 1] * right_boundary
        rhs[-1] = right_boundary
        values = solve_tridiagonal(lower, diagonal, upper, rhs)
        if save_history:
            history.append(values[:])

    if save_history:
        return x, times, values, history
    return x, times, values


def print_ode_results(
    x_fd: list[float],
    y_fd: list[float],
    x_fem: list[float],
    y_fem: list[float],
    y_exact: list[float],
) -> None:
    print("Задание 1. y'' + y'/x - 2y/x^2 = x, 0.7 <= x <= 1")
    print("      x        конечные разности       конечные элементы       точное")
    for target in (0.7, 0.8, 0.9, 1.0):
        i_fd = min(range(len(x_fd)), key=lambda i: abs(x_fd[i] - target))
        i_fem = min(range(len(x_fem)), key=lambda i: abs(x_fem[i] - target))
        i_exact = min(range(len(x_fd)), key=lambda i: abs(x_fd[i] - target))
        print(
            f"  {target:5.2f}      {y_fd[i_fd]: .10f}"
            f"           {y_fem[i_fem]: .10f}"
            f"           {y_exact[i_exact]: .10f}"
        )


def print_step_by_step(
    x_fd: list[float],
    y_fd: list[float],
    x_fem: list[float],
    y_fem: list[float],
    x_pde: list[float],
    history: list[list[float]],
) -> None:
    """Показать ход решения в виде короткой пошаговой записи."""
    print("\nПОШАГОВЫЙ РЕЖИМ")
    print("Шаг 1. Разностная сетка ОДУ.")
    print("  Построена сетка x_i=0.7+i*h, i=0,...,60, h=0.005.")
    print("  Внутренний узел аппроксимируется формулой")
    print("  (y[i-1]-2y[i]+y[i+1])/h^2")
    print("  +(1/x[i])(y[i+1]-y[i-1])/(2h)")
    print("  -(2/x[i]^2)y[i]=x[i].")
    print("  Затем полученная трехдиагональная по структуре система решена Гауссом.")

    print("\nШаг 2. Сравнение со значениями в контрольных узлах.")
    for i in (0, 12, 24, 36, 48, 60):
        print(
            f"  x={x_fd[i]:.3f}: МКР y={y_fd[i]: .8f}, "
            f"МКЭ y={y_fem[i]: .8f}"
        )

    print("\nШаг 3. Сборка левой границы МКЭ.")
    print("  На каждом элементе вычисляются локальные матрица и вектор.")
    print("  Локальные вклады суммируются в глобальную систему.")
    print("  Условие y(0.7)=0 подставлено в первую строку матрицы.")
    print("  Контрольное условие на правом конце внесено в последнюю строку.")

    print("\nШаг 4. Первый шаг неявной схемы для уравнения теплопроводности.")
    print("  Для k=1 собирается система с u^0=1-x/L:")
    left_history_index = min(1, len(history) - 1)
    print(
        f"  u(0,tau)={history[left_history_index][0]:.8f}, "
        f"u(L/2,tau)={history[left_history_index][len(x_pde)//2]:.8f}, "
        f"u(L,tau)={history[left_history_index][-1]:.8f}"
    )

    print("\nШаг 5. Последовательное решение временных слоев.")
    print("  На каждом шаге решается трехдиагональная система методом прогонки.")
    print("  Граничное условие слева проверяется по разности вперед:")
    print("  -0.1*(u1-u0)/h+u0=cos(t/tкон).")
    print("  Справа всегда задается u(L,t)=exp(-t/tкон).")


def save_plots(
    x_ode: list[float],
    y_fd: list[float],
    y_fem: list[float],
    y_exact: list[float],
    x_pde: list[float],
    times: list[float],
    history: list[list[float]],
    convergence_sizes: list[int],
    fd_errors: list[float],
    fem_errors: list[float],
    show: bool = False,
) -> None:
    """Построить и сохранить графики решений."""
    try:
        import matplotlib
        import numpy as np
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nГрафики не построены: библиотека matplotlib не установлена.")
        print("Установите ее командой: python3 -m pip install -r requirements.txt")
        return

    def add_hover(ax, curves) -> None:
        annotation = ax.annotate(
            "",
            xy=(0, 0),
            xytext=(12, 12),
            textcoords="offset points",
            bbox={"boxstyle": "round", "fc": "white", "alpha": 0.9},
        )
        annotation.set_visible(False)

        def on_motion(event) -> None:
            if event.inaxes != ax or event.xdata is None or event.ydata is None:
                annotation.set_visible(False)
                ax.figure.canvas.draw_idle()
                return

            x = event.xdata
            lines = [f"x={x:.6g}", f"y={event.ydata:.6g}"]
            for label, curve_x, curve_y in curves:
                data_x = np.asarray(curve_x)
                data_y = np.asarray(curve_y)
                if x < data_x[0] or x > data_x[-1]:
                    continue
                if ax.get_xscale() == "log":
                    sample_x = np.log10(data_x)
                    hover_x = np.log10(x)
                else:
                    sample_x = data_x
                    hover_x = x
                if ax.get_yscale() == "log":
                    sample_y = np.log10(data_y)
                else:
                    sample_y = data_y
                value = np.interp(hover_x, sample_x, sample_y)
                if ax.get_yscale() == "log":
                    value = 10 ** value
                lines.append(f"{label}: {value:.6g}")

            annotation.xy = (x, event.ydata)
            annotation.set_text("\n".join(lines))
            annotation.set_visible(True)
            ax.figure.canvas.draw_idle()

        ax.figure.canvas.mpl_connect("motion_notify_event", on_motion)

    plt.figure(figsize=(8, 5))
    plt.plot(x_ode, y_fd, "o-", markevery=max(1, len(x_ode) // 12),
             label="Конечные разности")
    plt.plot(x_ode, y_fem, "-", label="Конечные элементы")
    plt.plot(x_ode, y_exact, "--", linewidth=2, label="Аналитическое решение")
    plt.axhline(0.0, color="black", linewidth=0.5)
    plt.xlabel("x")
    plt.ylabel("y(x)")
    plt.title("Вариант 20. Решение краевой задачи для ОДУ")
    plt.grid(True, linestyle=":")
    plt.legend()
    hover_axes = plt.gca()
    add_hover(hover_axes, [
        ("МКР", x_ode, y_fd),
        ("МКЭ", x_ode, y_fem),
        ("Точное", x_ode, y_exact),
    ])
    plt.tight_layout()
    plt.savefig("variant20_ode.png", dpi=150)

    plt.figure(figsize=(8, 5))
    plt.plot(x_pde, history[-1], "b-", linewidth=2)
    plt.xlabel("x, м")
    plt.ylabel("u(x,10)")
    plt.title("Профиль решения параболического уравнения при t=10 с")
    plt.grid(True, linestyle=":")
    add_hover(plt.gca(), [("u(x,10)", x_pde, history[-1])])
    plt.tight_layout()
    plt.savefig("variant20_pde_profile.png", dpi=150)

    plt.figure(figsize=(8, 5))
    snapshot_times = (0, len(times) // 10, len(times) // 2, len(times) - 1)
    for index in snapshot_times:
        if index < len(history):
            plt.plot(x_pde, history[index],
                     label=f"t={times[index]:.1f} с")
    plt.xlabel("x, м")
    plt.ylabel("u(x,t)")
    plt.title("Ход решения во времени")
    plt.grid(True, linestyle=":")
    plt.legend()
    add_hover(plt.gca(), [
        (f"t={times[index]:.1f} с", x_pde, history[index])
        for index in snapshot_times
        if index < len(history)
    ])
    plt.tight_layout()
    plt.savefig("variant20_pde_history.png", dpi=150)

    plt.figure(figsize=(8, 5))
    plt.loglog(convergence_sizes, fd_errors, "o-", label="Метод конечных разностей")
    plt.loglog(convergence_sizes, fem_errors, "s-", label="Метод конечных элементов")
    plt.xlabel("Число разбиений")
    plt.ylabel("Среднеквадратичная погрешность")
    plt.title("Сходимость численных методов первого задания")
    plt.grid(True, which="both", linestyle=":")
    plt.legend()
    add_hover(plt.gca(), [
        ("МКР", convergence_sizes, fd_errors),
        ("МКЭ", convergence_sizes, fem_errors),
    ])
    plt.tight_layout()
    plt.savefig("variant20_ode_convergence.png", dpi=150)

    spatial_axis = np.array(x_pde)
    time_indices = np.linspace(0, len(times) - 1, 101).astype(int)
    time_axis = np.array(times)[time_indices]
    surface_values = np.array([history[index] for index in time_indices])
    X, T = np.meshgrid(spatial_axis, time_axis)
    fig = plt.figure(figsize=(9, 6))
    axes = fig.add_subplot(111, projection="3d")
    axes.plot_surface(X, T, surface_values, cmap="viridis",
                      linewidth=0, antialiased=True)
    axes.set_xlabel("x, м")
    axes.set_ylabel("t, с")
    axes.set_zlabel("u(x,t)")
    axes.set_title("Поверхность решения u(x,t)")
    fig.tight_layout()
    fig.savefig("variant20_pde_surface.png", dpi=150)

    plt.figure(figsize=(9, 5))
    heatmap_values = np.array([history[index] for index in time_indices]).T
    plt.imshow(
        heatmap_values,
        origin="lower",
        aspect="auto",
        extent=(time_axis[0], time_axis[-1], spatial_axis[0], spatial_axis[-1]),
        cmap="viridis",
    )
    plt.colorbar(label="u(x,t)")
    plt.xlabel("t, с")
    plt.ylabel("x, м")
    plt.title("Тепловая карта решения u(x,t)")
    plt.tight_layout()
    plt.savefig("variant20_pde_heatmap.png", dpi=150)

    print("\nПостроены графики:")
    print("  variant20_ode.png")
    print("  variant20_ode_convergence.png")
    print("  variant20_pde_profile.png")
    print("  variant20_pde_history.png")
    print("  variant20_pde_surface.png")
    print("  variant20_pde_heatmap.png")
    if show:
        plt.show()


def print_initial_conditions() -> None:
    """Вывести исходные условия из постановки задачи."""
    print("\nИСХОДНЫЕ УСЛОВИЯ ЗАДАНИЯ")
    print("Задание 1:")
    print("  y(0.7)=0")
    print("  -y'(1)+0.5*y(1)=1")
    print("  Правая часть ОДУ: f(x)=x")
    print("Задание 2:")
    print("  -0.1*u_x(0,t)+u(0,t)=cos(t/tкон)")
    print("  u(L,t)=exp(-t/tкон)")
    print("  u(x,0)=1-x/L")
    print("  a^2=0.5, b=0.1, c=0.2")
    print("  f(x,t)=2*exp(-x/L-t/tкон)")


def print_error_checks(
    x_fd: list[float],
    y_fd: list[float],
    y_fem: list[float],
    y_exact: list[float],
    x_pde: list[float],
    final_values: list[float],
) -> None:
    """Проверить невязки и погрешности сеточных решений."""
    fd_error = math.sqrt(
        sum((fd - exact) ** 2 for fd, exact in zip(y_fd, y_exact))
        / len(y_exact)
    )
    fem_error = math.sqrt(
        sum((fem - exact) ** 2 for fem, exact in zip(y_fem, y_exact))
        / len(y_exact)
    )
    method_difference = max(abs(fd - fem) for fd, fem in zip(y_fd, y_fem))
    left_residual_fd = y_fd[0]
    h_fd = x_fd[-1] - x_fd[-2]
    y_prime_right = (
        3.0 * y_fd[-1] - 4.0 * y_fd[-2] + y_fd[-3]
    ) / (2.0 * h_fd)
    right_fd = -y_prime_right + 0.5 * y_fd[-1]

    print("\nПРОВЕРКА ПОГРЕШНОСТЕЙ И НЕВЯЗОК")
    print(f"  Среднеквадратичная ошибка МКР к точному решению: {fd_error:.3e}")
    print(f"  Среднеквадратичная ошибка МКЭ к точному решению: {fem_error:.3e}")
    print(f"  Максимальное расхождение МКР и МКЭ: {method_difference:.3e}")
    print(f"  Невязка y(0.7)=0 в МКР: {abs(left_residual_fd):.3e}")
    print(f"  Невязка -y'(1)+0.5y(1)=1 в МКР: {abs(right_fd - 1.0):.3e}")

    h = x_pde[1] - x_pde[0]
    alpha, beta = -0.1, 1.0
    left_pde_residual = (
        alpha * (final_values[1] - final_values[0]) / h
        + beta * final_values[0]
        - math.cos(1.0)
    )
    right_pde_residual = final_values[-1] - math.exp(-1.0)
    print(f"  Невязка левого граничного условия ПДУ при t=10: "
          f"{abs(left_pde_residual):.3e}")
    print(f"  Невязка правого граничного условия ПДУ при t=10: "
          f"{abs(right_pde_residual):.3e}")


def get_grid_convergence() -> tuple[list[int], list[float], list[float]]:
    """Посчитать погрешности МКР и МКЭ для нескольких сеток."""
    sizes = [10, 20, 40, 80]
    fd_errors: list[float] = []
    fem_errors: list[float] = []
    for size in sizes:
        x_fd, y_fd = solve_ode_finite_differences(size)
        x_fem, y_fem = solve_ode_finite_elements(size)
        y_exact_fd = solve_ode_analytical(x_fd)
        y_exact_fem = solve_ode_analytical(x_fem)
        fd_errors.append(math.sqrt(
            sum((fd - exact) ** 2 for fd, exact in zip(y_fd, y_exact_fd))
            / len(y_exact_fd)
        ))
        fem_errors.append(math.sqrt(
            sum((fem - exact) ** 2 for fem, exact in zip(y_fem, y_exact_fem))
            / len(y_exact_fem)
        ))
    return sizes, fd_errors, fem_errors


def parse_arguments() -> argparse.Namespace:
    """Обработать параметры запуска программы."""
    parser = argparse.ArgumentParser(
        description="Численное решение расчетной работы, вариант 20"
    )
    parser.add_argument(
        "-s", "--step-by-step",
        action="store_true",
        help="показать ход решения так, как при ручном расчете",
    )
    parser.add_argument(
        "-p", "--plot",
        action="store_true",
        help="сохранить графики решения в PNG-файлы",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="показать интерактивные окна графиков с координатами курсора",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    # Основная сетка ОДУ используется для обоих численных методов.
    elements = 60
    x_fd, y_fd = solve_ode_finite_differences(elements)
    x_fem, y_fem = solve_ode_finite_elements(elements)
    y_exact = solve_ode_analytical(x_fd)
    print_ode_results(x_fd, y_fd, x_fem, y_fem, y_exact)
    print_initial_conditions()

    # Историю ПДУ запрашиваем только в режимах, где нужны графики или пошаговый отчет.
    need_history = arguments.plot or arguments.step_by_step or arguments.show
    pde_result = solve_heat_equation(save_history=need_history)
    if need_history:
        x, times, final_values, history = pde_result
    else:
        x, times, final_values = pde_result
        history = []
    output_path = Path(__file__).with_name("variant20_pde_final.csv")
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file, lineterminator="\n")
        writer.writerow(("x_m", "u_x_t10"))
        writer.writerows(zip(x, final_values))

    print("\nЗадание 2. Неявная схема backward Euler")
    print(f"  h = {x[1] - x[0]:.6g} м, tau = {times[1] - times[0]:.6g} с")
    print(f"  t = 10 с: u(0,t) = {final_values[0]:.10f}")
    print(f"  t = 10 с: u(L/2,t) = {final_values[len(final_values) // 2]:.10f}")
    print(f"  t = 10 с: u(L,t) = {final_values[-1]:.10f}")
    print(f"  Профиль записан в {output_path.name}")
    print_error_checks(x_fd, y_fd, y_fem, y_exact, x, final_values)

    convergence_sizes, fd_errors, fem_errors = get_grid_convergence()
    print("\nСХОДИМОСТЬ ПРИ ИЗМЕЛЬЧЕНИИ СЕТКИ")
    print("  разбиений |       МКР RMS       |       МКЭ RMS")
    for size, fd_error, fem_error in zip(
        convergence_sizes, fd_errors, fem_errors
    ):
        print(f"  {size:10d} | {fd_error:16.3e} | {fem_error:16.3e}")

    if arguments.step_by_step:
        print_step_by_step(x_fd, y_fd, x_fem, y_fem, x, history)

    if arguments.plot or arguments.show:
        save_plots(
            x_fd,
            y_fd,
            y_fem,
            y_exact,
            x,
            times,
            history,
            convergence_sizes,
            fd_errors,
            fem_errors,
            show=arguments.show,
        )


if __name__ == "__main__":
    main()
