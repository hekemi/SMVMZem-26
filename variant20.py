# Расчётная работа, вариант 20. Две задачи численными методами.

# Задание 1: y'' + y'/x - 2y/x^2 = x на [0.7; 1], y(0.7)=0, -y'(1)+0.5y(1)=1 (МКР и МКЭ).
# Задание 2: u_t = a^2 u_xx + b u_x + c u + f(x,t), неявная схема (МКР) и МКЭ.

# Запуск (консоль):        python3 variant20.py
# Окно с графиками:        python3 variant20.py --gui
# Сохранить графики в PNG: python3 variant20.py --save
# Параметры сеток:         python3 variant20.py --n 200 --nx 100 --nt 500
# python variant20.py --task 2 --nx 100 --nt 400 --gui
# Зависимости: numpy, scipy, matplotlib; для окна ещё Tkinter (python3-tk).

import argparse
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_banded
import scipy.sparse as sp

# === Параметры расчёта ===
# По умолчанию в каждой пространственной сетке N интервалов и N+1 узлов.
# Для исследования сходимости задаются отдельные наборы сеток: в первой
# задаче меняется N, во второй одновременно уменьшаются шаги по x и по времени.
TASK1_INTERVALS = 100
TASK2_X_INTERVALS = 100
TASK2_TIME_INTERVALS = 500
TASK1_CONVERGENCE = (10, 20, 40, 80, 160)
TASK2_CONVERGENCE = ((10, 25), (20, 50), (40, 100), (80, 200), (160, 400))
# Более мелкая сетка используется как численный эталон для задачи 2.
REF_NX, REF_NT = 800, 800   # сетка эталонного решения задания 2


# === Задание 1 ===
# Границы отрезка и корень характеристического уравнения однородной задачи.
A, B = 0.7, 1.0
S2 = np.sqrt(2.0)


def exact_ode(x):
    """Вычисляет аналитическое решение уравнения Эйлера на заданных x."""
    # Подстановка общего решения в два граничных условия даёт систему
    # для C1 и C2. Решаем её один раз на вызов и вычисляем ответ для x.
    m = np.array([
        [A**S2, A**-S2],
        [-S2 + 0.5, S2 + 0.5],
    ])
    r = np.array([-A**3 / 7.0, 1.0 + 3.0 / 7.0 - 0.5 / 7.0])
    c1, c2 = np.linalg.solve(m, r)
    x = np.asarray(x, dtype=float)
    return x**3 / 7.0 + c1 * x**S2 + c2 * x**-S2


def solve_ode_fdm(n=TASK1_INTERVALS):
    # Метод конечных разностей второго порядка. Центральные разности
    # превращают дифференциальное уравнение во внутренней точке в строку
    # трёхдиагональной системы.
    if n < 3:
        raise ValueError("Для МКР нужны хотя бы 3 интервала.")
    x = np.linspace(A, B, n + 1)
    h = (B - A) / n
    # solve_banded ожидает диагонали в специальном массиве из трёх строк:
    # верхняя, главная и нижняя. rhs — правая часть системы.
    bands = np.zeros((3, n + 1))
    upper, diagonal, lower = bands
    rhs = np.zeros(n + 1)
    # Коэффициенты при y[i-1] и y[i+1] после аппроксимации y'' и y'/x.
    left = 1.0 / h**2 - 0.5 / (h * x[1:-1])
    right = 1.0 / h**2 + 0.5 / (h * x[1:-1])
    lower[:-2] = left
    diagonal[1:-1] = -2.0 / h**2 - 2.0 / x[1:-1]**2
    upper[2:] = right
    rhs[1:-1] = x[1:-1]
    diagonal[0] = 1.0            # y(0.7) = 0
    # На правой границе применяем одностороннюю формулу второго порядка
    # для производной. В неё входит y[n-2], поэтому заменяем его выражением
    # из уравнения в предыдущем узле; так граничная строка остаётся
    # трёхдиагональной и может решаться тем же методом прогонки.
    weight = (-0.5 / h) / left[-1]
    lower[-2] = 2.0 / h - weight * diagonal[-2]
    diagonal[-1] = -1.5 / h + 0.5 - weight * right[-1]
    rhs[-1] = 1.0 - weight * rhs[-2]
    return x, solve_banded((1, 1), bands, rhs)


def solve_ode_fem(n=TASK1_INTERVALS):
    # Метод конечных элементов Галёркина с линейными функциями на каждом
    # отрезке сетки. После умножения уравнения на x его диффузионная часть
    # записывается как производная (x*y')', что удобно для слабой формы.
    if n < 1:
        raise ValueError("Нужен хотя бы 1 элемент.")
    x = np.linspace(A, B, n + 1)
    # Глобальная матрица имеет только главную и две соседние диагонали:
    # линейный конечный элемент связывает только два своих узла.
    bands = np.zeros((3, n + 1))
    upper, diagonal, lower = bands
    rhs = np.zeros(n + 1)
    # Две точки Гаусса на [-1, 1] и значения линейных базисных функций
    # в этих точках; они используются для численного интегрирования.
    pts = np.array([-1.0, 1.0]) / np.sqrt(3.0)
    basis = np.column_stack(((1.0 - pts) / 2.0, (1.0 + pts) / 2.0))
    for e in range(n):
        xl, xr = x[e:e + 2]
        h = xr - xl
        d = np.array([-1.0, 1.0]) / h
        xq = (xl + xr) / 2.0 + h / 2.0 * pts
        w = h / 2.0
        # Локальная матрица элемента: производная часть и член с y/x.
        # Затем локальные коэффициенты добавляются в соответствующие
        # диагонали глобальной трёхдиагональной матрицы.
        local = w * np.sum(xq) * np.outer(d, d)
        local += basis.T @ ((w * 2.0 / xq)[:, None] * basis)
        diagonal[e:e + 2] += local.diagonal()
        upper[e + 1] += local[0, 1]
        lower[e] += local[1, 0]
        # Интеграл правой части переносится в локальный вектор нагрузки,
        # а затем суммируется в глобальном rhs.
        rhs[e:e + 2] -= basis.T @ (w * xq**2)
    # Условие Робена включается в слабую форму как граничный вклад
    # в последнюю строку системы.
    diagonal[-1] -= 0.5
    rhs[-1] -= 1.0
    # Условие Дирихле задаёт значение первого узла непосредственно.
    # Соседняя связь с этим известным нулём удаляется из системы.
    diagonal[0] = 1.0
    upper[1] = 0.0
    rhs[0] = 0.0
    rhs[1] -= 0.0
    return x, solve_banded((1, 1), bands, rhs)


def ode_convergence():
    # Считаем максимальную ошибку на нескольких сетках. При уменьшении шага
    # вдвое порядок оценивается как log2(E_h / E_(h/2)).
    sizes = np.array(TASK1_CONVERGENCE)
    errors = np.empty((2, len(sizes)))
    for j, n in enumerate(sizes):
        x, yf = solve_ode_fdm(n)
        _, ye = solve_ode_fem(n)
        ref = exact_ode(x)
        errors[:, j] = (np.max(np.abs(yf - ref)), np.max(np.abs(ye - ref)))
    orders = np.log2(errors[:, :-1] / errors[:, 1:])
    return sizes, errors, orders


def run_task1(n=TASK1_INTERVALS):
    # Решаем задачу двумя численными методами, сравниваем с точным решением
    # и печатаем значения, погрешности и таблицу наблюдаемой сходимости.
    x, yf = solve_ode_fdm(n)
    _, ye = solve_ode_fem(n)
    ref = exact_ode(x)
    conv = ode_convergence()
    sizes, errors, orders = conv
    print(f"Задание 1. N = {n}, узлов = {x.size}, h = {x[1] - x[0]:.6g}")
    print(f"{'x':>8} {'МКР':>14} {'МКЭ':>14} {'Аналитическое':>15}")
    for i in np.linspace(0, n, min(5, n + 1), dtype=int):
        print(f"{x[i]:8.4f} {yf[i]:14.8f} {ye[i]:14.8f} {ref[i]:15.8f}")
    print_errors("МКР", yf - ref)
    print_errors("МКЭ", ye - ref)
    print("Сходимость при делении шага пополам")
    print(f"{'N':>5} {'Ошибка МКР':>14} {'Ошибка МКЭ':>14} {'p МКР':>9} {'p МКЭ':>9}")
    for i, s in enumerate(sizes):
        rates = (f"{orders[0, i - 1]:9.4f} {orders[1, i - 1]:9.4f}" if i
                 else f"{'-':>9} {'-':>9}")
        print(f"{s:5d} {errors[0, i]:14.12f} {errors[1, i]:14.12f} {rates}")
    return x, yf, ye, ref, conv


ODE_STEPS = (
    # Эти пояснения показываются в боковой панели графического интерфейса.
    ("1. Приводим к уравнению Эйлера",
     "Умножаем на x². Однородная часть — уравнение Эйлера, решение ищем в виде x^r.",
     (r"$x^2y''+xy'-2y=x^3$", r"$r^2-2=0,\ r=\pm\sqrt{2}$")),
    ("2. Частное решение",
     "Правая часть x³ подбирается как Cx³: (6+3−2)C = 1.",
     (r"$y_p=\frac{x^3}{7}$",)),
    ("3. Общее решение",
     "Сумма частного и общего однородного решений.",
     (r"$y=\frac{x^3}{7}+C_1x^{\sqrt{2}}+C_2x^{-\sqrt{2}}$",)),
    ("4. Граничные условия",
     "Условие y(0,7)=0 и −y'(1)+0,5y(1)=1 дают линейную систему 2×2 для C₁, C₂, которую решает программа.",
     (r"$y(0.7)=0$", r"$-y'(1)+0.5\,y(1)=1$")),
)


# === Задание 2: нестационарное уравнение теплопроводности ===
# AA, BB, CC соответствуют коэффициентам a², b и c в уравнении.
AA, BB, CC = 0.5, 0.1, 0.2     # a^2, b, c
LEN, TEND = 0.5, 10.0
# Граничные коэффициенты для условия Робена на x=0.
ALPHA, BETA = -0.1, 1.0


# Заданные функции начального/граничных условий и источника.
# В phi1 и phi2 время нормировано на длительность расчёта TEND.
def phi1(t):
    return np.cos(t / TEND)


def phi2(t):
    return np.exp(-t / TEND)


def psi(x):
    return 1.0 - x / LEN


def source(x, t):
    return 2.0 * np.exp(-x / LEN - t / TEND)


def solve_heat_fdm(nx=TASK2_X_INTERVALS, nt=TASK2_TIME_INTERVALS):
    # Метод конечных разностей: неявный Эйлер по времени и центральные
    # разности по пространству. На каждом временном слое решается одна
    # трёхдиагональная система.
    if nx < 3 or nt < 1:
        raise ValueError("Нужно nx >= 3 и nt >= 1.")
    h, tau = LEN / nx, TEND / nt
    x = np.linspace(0.0, LEN, nx + 1)
    t = np.linspace(0.0, TEND, nt + 1)
    u = np.empty((nt + 1, nx + 1))
    # Начальное распределение температуры задаётся сразу во всех узлах.
    u[0] = psi(x)
    # Коэффициенты строки неявной системы во внутренних узлах:
    # нижняя, главная и верхняя диагонали после переноса членов влево.
    lo = -AA / h**2 + BB / (2 * h)
    ce = 1.0 / tau + 2 * AA / h**2 - CC
    up = -AA / h**2 - BB / (2 * h)
    bands = np.zeros((3, nx + 1))
    upper, diagonal, lower = bands
    lower[:-2] = lo
    diagonal[1:-1] = ce
    upper[2:] = up
    # Левое условие Робена аппроксимируется односторонней производной
    # второго порядка. Чтобы сохранить трёхдиагональную систему, u2
    # исключается с помощью уравнения во внутреннем узле i=1.
    weight = (-ALPHA / (2 * h)) / up
    diagonal[0] = BETA - 1.5 * ALPHA / h - weight * lo
    upper[1] = 2.0 * ALPHA / h - weight * ce
    diagonal[-1] = 1.0           # u(L,t) = exp(-t/T)
    lower[-2] = 0.0
    rhs = np.empty(nx + 1)
    for k in range(1, nt + 1):
        # Правая часть использует решение предыдущего слоя и источник
        # на новом слое (неявный шаг по времени).
        rhs[1:-1] = u[k - 1, 1:-1] / tau + source(x[1:-1], t[k])
        rhs[0] = phi1(t[k]) - weight * rhs[1]
        rhs[-1] = phi2(t[k])
        u[k] = solve_banded((1, 1), bands, rhs)
    return x, t, u


def solve_heat_fem(nx=TASK2_X_INTERVALS, nt=TASK2_TIME_INTERVALS):
    # Линейный МКЭ по пространству и неявный Эйлер по времени.
    # На каждом шаге решается (M + tau*K) u_new = M*u_old + tau*F,
    # где M — матрица масс, K — матрица пространственных операторов,
    # F — вектор нагрузки от источника и граничного условия.
    if nx < 3 or nt < 1:
        raise ValueError("Нужно nx >= 3 и nt >= 1.")
    h, tau = LEN / nx, TEND / nt
    x = np.linspace(0.0, LEN, nx + 1)
    t = np.linspace(0.0, TEND, nt + 1)
    n = nx + 1
    # Для линейных элементов на равномерной сетке матрицы масс и
    # производных имеют аналитические диагональные и соседние элементы.
    m_d = np.full(n, 2 * h / 3); m_d[[0, -1]] /= 2
    m_o = np.full(n - 1, h / 6)
    s_d = np.full(n, 2 / h); s_d[[0, -1]] /= 2
    s_o = np.full(n - 1, -1 / h)
    # C — матрица конвективного члена; интегрирование по частям задаёт
    # ненулевые крайние диагональные элементы.
    c_d = np.zeros(n); c_d[0], c_d[-1] = -0.5, 0.5
    c_u = np.full(n - 1, 0.5)      # (i, i+1)
    c_l = np.full(n - 1, -0.5)     # (i+1, i)
    # Собираем K из диффузионной (S), конвективной (C) и реакционной (M)
    # частей. Условие Робена добавляет граничный член в левый диагональный
    # элемент; справа значение Дирихле задаётся напрямую.
    k_d = AA * s_d - BB * c_d - CC * m_d
    k_d[0] += -AA * BETA / ALPHA
    k_u = AA * s_o - BB * c_u - CC * m_o
    k_l = AA * s_o - BB * c_l - CC * m_o
    sys_d = m_d + tau * k_d
    sys_u = m_o + tau * k_u
    sys_l = m_o + tau * k_l
    bands = np.zeros((3, n))
    bands[1] = sys_d
    bands[0, 1:] = sys_u
    bands[2, :-1] = sys_l
    bands[1, -1] = 1.0; bands[2, -2] = 0.0   # Дирихле справа
    g = np.array([-1.0, 1.0]) / np.sqrt(3.0)
    u = np.empty((nt + 1, n))
    u[0] = psi(x)
    for k in range(1, nt + 1):
        tk = t[k]
        # Интегрируем источник на каждом элементе в двух точках Гаусса
        # и распределяем вклад по двум локальным базисным функциям.
        load = np.zeros(n)
        for e in range(nx):
            xq = x[e] + h * (1 + g) / 2
            fq = source(xq, tk)
            wq = h / 2
            load[e] += wq * np.sum(fq * (x[e + 1] - xq) / h)
            load[e + 1] += wq * np.sum(fq * (xq - x[e]) / h)
        # Вычисляем M*u на трёх диагоналях, затем добавляем tau*F.
        rhs = m_d * u[k - 1]
        rhs[1:] += m_o * u[k - 1, :-1]
        rhs[:-1] += m_o * u[k - 1, 1:]
        rhs += tau * load
        rhs[0] -= tau * AA * phi1(tk) / ALPHA
        rhs[-1] = phi2(tk)
        u[k] = solve_banded((1, 1), bands, rhs)
    return x, t, u


@lru_cache(maxsize=1)
def reference_heat():
    # Строим высокоточное опорное решение методом прямых: пространство
    # дискретизуется на мелкой сетке, а полученная система ОДУ интегрируется
    # неявным решателем Radau с малыми допусками ошибки.
    n = REF_NX
    h = LEN / n
    x = np.linspace(0.0, LEN, n + 1)
    xi = x[1:-1]
    m = n - 1
    d = AA / h**2
    lo, ce, up = d - BB / (2 * h), -2 * d + CC, d + BB / (2 * h)
    den = BETA - 1.5 * ALPHA / h
    p1 = -2.0 * ALPHA / (h * den)
    p2 = ALPHA / (2 * h * den)
    # Собираем разреженную трёхдиагональную матрицу для внутренних узлов.
    # Первый узел содержит поправки от аппроксимации левого условия Робена.
    main = np.full(m, ce)
    main[0] += lo * p1
    upper = np.full(m - 1, up)
    upper[0] += lo * p2
    mat = (
        sp.diags(np.full(m - 1, lo), offsets=-1, shape=(m, m), format="csc")
        + sp.diags(main, offsets=0, shape=(m, m), format="csc")
        + sp.diags(upper, offsets=1, shape=(m, m), format="csc")
    )

    def forcing(t):
        # Источник для внутренних узлов; слагаемые от обоих граничных
        # условий перенесены в правую часть системы ОДУ.
        g = source(xi, t)
        g[0] += lo * phi1(t) / den
        g[-1] += up * phi2(t)
        return g

    t_eval = np.linspace(0.0, TEND, REF_NT + 1)
    sol = solve_ivp(lambda t, u: mat @ u + forcing(t), (0, TEND), psi(xi),
                    method="Radau", jac=mat, t_eval=t_eval, rtol=1e-10, atol=1e-12)
    # Восстанавливаем решение во внутренних узлах и на правой границе.
    # Значение слева восстанавливается из аппроксимированного условия Робена.
    inner = sol.y.T
    out = np.empty((REF_NT + 1, n + 1))
    out[:, 1:-1] = inner
    out[:, -1] = phi2(t_eval)
    out[:, 0] = (phi1(t_eval) - ALPHA * (4 * inner[:, 0] - inner[:, 1]) / (2 * h)) / den
    out[0] = psi(x)
    return x, t_eval, out


def reference_on(x, t):
    # Выбираем значения эталонного решения на узлах переданной сетки.
    # Индексы округляются, поскольку расчётные сетки должны совпадать
    # с подмножеством узлов эталонной сетки.
    xr, tr, ur = reference_heat()
    ix = np.rint(np.arange(len(x)) * (len(xr) - 1) / (len(x) - 1)).astype(int)
    it = np.rint(np.arange(len(t)) * (len(tr) - 1) / (len(t) - 1)).astype(int)
    return ur[np.ix_(it, ix)]


def heat_convergence():
    # Для каждой пары (Nx, Nt) сравниваем оба численных метода с эталоном
    # в конечный момент времени и оцениваем порядок при делении шагов пополам.
    rows = []
    for nx, nt in TASK2_CONVERGENCE:
        x, t, uf = solve_heat_fdm(nx, nt)
        _, _, ue = solve_heat_fem(nx, nt)
        ref = reference_on(x, t)
        rows.append((nx, nt, np.max(np.abs(uf[-1] - ref[-1])), np.max(np.abs(ue[-1] - ref[-1]))))
    errs = np.array([[r[2], r[3]] for r in rows]).T
    orders = np.log2(errs[:, :-1] / errs[:, 1:])
    return rows, orders


def heat_residuals(x, t, u):
    # Проверяем, насколько решение МКР удовлетворяет исходному уравнению
    # и обоим граничным условиям на каждом временном слое.
    h, tau = x[1] - x[0], t[1] - t[0]
    new = u[1:]
    ut = (new[:, 1:-1] - u[:-1, 1:-1]) / tau
    ux = (new[:, 2:] - new[:, :-2]) / (2 * h)
    uxx = (new[:, 2:] - 2 * new[:, 1:-1] + new[:, :-2]) / h**2
    res = ut - AA * uxx - BB * ux - CC * new[:, 1:-1] - source(x[1:-1], t[1:, None])
    left = ALPHA * (-3 * new[:, 0] + 4 * new[:, 1] - new[:, 2]) / (2 * h) + BETA * new[:, 0] - phi1(t[1:])
    return np.max(np.abs(res)), np.max(np.abs(left)), np.max(np.abs(new[:, -1] - phi2(t[1:])))


def run_task2(nx=TASK2_X_INTERVALS, nt=TASK2_TIME_INTERVALS):
    # Выполняем расчёты МКР и МКЭ, печатаем выборку значений и ошибки.
    # Эталон сравнивается напрямую, только если его сетка содержит все узлы
    # расчётной сетки; затем выводятся невязки и таблица сходимости.
    x, t, uf = solve_heat_fdm(nx, nt)
    _, _, ue = solve_heat_fem(nx, nt)
    ref = reference_on(x, t) if (REF_NX % nx == 0 and REF_NT % nt == 0) else None
    print(f"\nЗадание 2. Nx = {nx}, h = {x[1]:.6g}; Nt = {nt}, tau = {t[1]:.6g}")
    xi = np.linspace(0, nx, min(5, nx + 1), dtype=int)
    ti = np.linspace(0, nt, min(6, nt + 1), dtype=int)
    print("Значения МКР на выбранных слоях")
    print(f"{'t':>8}" + "".join(f"{f'x={x[i]:.3g}':>14}" for i in xi))
    for k in ti:
        print(f"{t[k]:8.4f}" + "".join(f"{uf[k, i]:14.8f}" for i in xi))
    if ref is not None:
        print("Сравнение при t = t_кон")
        print(f"{'x':>8} {'МКР':>14} {'МКЭ':>14} {'Эталон':>14}")
        for i in xi:
            print(f"{x[i]:8.4f} {uf[-1, i]:14.8f} {ue[-1, i]:14.8f} {ref[-1, i]:14.8f}")
        print_errors("МКР (последний слой)", uf[-1] - ref[-1])
        print_errors("МКЭ (последний слой)", ue[-1] - ref[-1])
        print_errors("МКР (все слои)", uf[1:] - ref[1:])
        print_errors("МКЭ (все слои)", ue[1:] - ref[1:])
    r = heat_residuals(x, t, uf)
    print(f"Невязки МКР (уравнение, левое ГУ, правое ГУ): {r[0]:.15f}, {r[1]:.15f}, {r[2]:.15f}")
    rows, orders = heat_convergence()
    print("Сходимость (h и tau уменьшаются вдвое), ошибка на t = t_кон")
    print(f"{'Nx':>5} {'Nt':>5} {'Ошибка МКР':>14} {'Ошибка МКЭ':>14} {'p МКР':>8} {'p МКЭ':>8}")
    for i, (a, b, e1, e2) in enumerate(rows):
        pr = f"{orders[0, i - 1]:8.3f} {orders[1, i - 1]:8.3f}" if i else f"{'-':>8} {'-':>8}"
        print(f"{a:5d} {b:5d} {e1:14.12f} {e2:14.12f} {pr}")
    return x, t, uf, ue, ref, (rows, orders)


HEAT_STEPS = (
    # Пошаговое описание схемы для панели графического интерфейса.
    ("1. Сетка", "Узлы x_i = ih, h = L/N_x; t_k = k·tau, tau = t_кон/N_t. Время в условиях: t̄ = t/t_кон.", ()),
    ("2. Неявная схема",
     "Все пространственные члены берутся на новом слое k+1. Схема абсолютно устойчива, порядок O(tau + h²).",
     (r"$\frac{u_i^{k+1}-u_i^k}{\tau}=a^2\frac{u_{i+1}-2u_i+u_{i-1}}{h^2}$",
      r"$+\,b\frac{u_{i+1}-u_{i-1}}{2h}+c\,u_i+f_i^{k+1}$")),
    ("3. Граничные условия",
     "Условие третьего рода слева аппроксимируется односторонней разностью 2-го порядка, u_N задаётся напрямую. Неизвестное u_2 исключается с помощью уравнения в узле 1, поэтому матрица остаётся трёхдиагональной (метод прогонки).",
     (r"$\alpha\frac{-3u_0+4u_1-u_2}{2h}+\beta u_0=\varphi_1$", r"$u_N=\varphi_2$")),
    ("4. МКЭ",
     "Слабая форма с линейными функциями. Условие слева входит естественным образом, система: (M + tau·K)u^{k+1} = M u^k + tau·F.",
     (r"$(u_t,v)+a^2(u_x,v_x)-b(u_x,v)-c(u,v)+a^2u_x(0)v(0)=(f,v)$",)),
    ("5. Эталон",
     "Аналитического решения у этой задачи нет в простом виде, поэтому эталоном служит метод прямых на 800 интервалах с интегратором Radau (rtol = 1e-10).", ()),
    ("Угол x = L, t = 0",
     "Начальное значение u(L,0)=0 не совпадает с φ₂(0)=1. Граничное условие применяется с первого слоя t > 0, поэтому ошибка на ранних слоях больше, чем на последнем.", ()),
)


# === Вывод и графики ===
def print_errors(label, err):
    # Максимальная ошибка показывает худшее отклонение, RMSE — среднее
    # квадратичное отклонение по всем переданным точкам.
    print(f"{label}: max |ошибка| = {np.max(np.abs(err)):.12f}, RMSE = {np.sqrt(np.mean(err**2)):.12f}")


def draw_ode_solutions(fig, data):
    # Сравниваем аналитическое решение с МКР и МКЭ на одной диаграмме.
    # Для гладкой кривой аналитическая функция вычисляется на плотной сетке.
    x, yf, ye, ref, _ = data
    ax = fig.add_subplot(111)
    dense = np.linspace(x[0], x[-1], 400)
    ax.plot(dense, exact_ode(dense), "0.2", label="Аналитическое")
    ax.plot(x, yf, "o", ms=3, mfc="none", color="tab:blue", label="МКР")
    ax.plot(x, ye, "s--", ms=3, mfc="none", color="tab:orange", label="МКЭ")
    ax.set(title="Решения на общей сетке", xlabel="x", ylabel="y(x)")
    ax.grid(alpha=.3); ax.legend()


def draw_ode_errors(fig, data):
    # Показываем знаковую разность между численным и аналитическим ответами.
    x, yf, ye, ref, _ = data
    ax = fig.add_subplot(111)
    ax.plot(x, yf - ref, label="МКР"); ax.plot(x, ye - ref, label="МКЭ")
    ax.axhline(0, color="0.6", lw=1)
    ax.set(title="Численное решение − аналитическое", xlabel="x", ylabel="Погрешность")
    ax.grid(alpha=.3); ax.legend()


def draw_ode_conv(fig, data):
    # Слева — уменьшение абсолютной ошибки, справа — оценка порядка метода.
    # При втором порядке график p должен приближаться к значению 2.
    sizes, errs, orders = data[4]
    a1 = fig.add_subplot(121); a2 = fig.add_subplot(122)
    h = (B - A) / sizes
    for i, nm in enumerate(("МКР", "МКЭ")):
        a1.loglog(h, errs[i], "o-", label=nm)
        a2.plot(sizes[1:], orders[i], "o-", label=nm)
    a2.axhline(2, color="0.6", ls="--", label="Порядок 2")
    a1.set(title="Максимальная ошибка", xlabel="h", ylabel="max |ошибка|")
    a2.set(title="Наблюдаемый порядок", xlabel="N", ylabel="p")
    for a in (a1, a2):
        a.grid(alpha=.3); a.legend()


def draw_heat_profile(fig, data, k):
    # Срез u(x,t) для выбранного временного слоя k; эталон может отсутствовать,
    # если сетка расчёта не согласована с сеткой опорного решения.
    x, t, uf, ue, ref, _ = data
    ax = fig.add_subplot(111)
    if ref is not None:
        ax.plot(x, ref[k], "0.2", label="Эталон")
    ax.plot(x, uf[k], "--", color="tab:blue", label="МКР")
    ax.plot(x, ue[k], ":", color="tab:orange", lw=2, label="МКЭ")
    ax.set(title=f"Профиль при t = {t[k]:.4g} с", xlabel="x, м", ylabel="u(x,t)")
    lo, hi = np.min(uf), np.max(uf)
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    ax.grid(alpha=.3); ax.legend()


def draw_heat_map(fig, data):
    # Цветовая карта показывает распределение решения по пространству и времени.
    x, t, uf = data[:3]
    ax = fig.add_subplot(111)
    im = ax.pcolormesh(x, t, uf, shading="nearest", cmap="viridis", rasterized=True)
    fig.colorbar(im, ax=ax, label="u(x,t)")
    ax.set(title="Карта решения МКР", xlabel="x, м", ylabel="t, с")


def draw_heat_surface(fig, data):
    # Трёхмерная поверхность строится по МКР. Для быстрой отрисовки число
    # отображаемых узлов ограничено, но сам расчёт выполняется на полной сетке.
    x, t, uf = data[:3]
    ax = fig.add_subplot(111, projection="3d")
    ix = np.linspace(0, len(x) - 1, min(len(x), 55), dtype=int)
    it = np.linspace(0, len(t) - 1, min(len(t), 65), dtype=int)
    xx, tt = np.meshgrid(x[ix], t[it])
    ax.plot_surface(xx, tt, uf[np.ix_(it, ix)], cmap="viridis")
    ax.set(xlabel="x, м", ylabel="t, с", zlabel="u", title="Поверхность u(x,t), МКР")


def draw_heat_errors(fig, data):
    # Для каждого времени строим максимальную по x ошибку относительно эталона.
    x, t, uf, ue, ref, _ = data
    ax = fig.add_subplot(111)
    if ref is None:
        ax.text(.5, .5, "Эталон доступен при Nx | 800 и Nt | 800", ha="center")
        return
    ax.semilogy(t[1:], np.max(np.abs(uf[1:] - ref[1:]), axis=1), label="МКР")
    ax.semilogy(t[1:], np.max(np.abs(ue[1:] - ref[1:]), axis=1), label="МКЭ")
    ax.set(title="Максимальная по x ошибка на слое", xlabel="t, с", ylabel="max |u − эталон|")
    ax.grid(alpha=.3); ax.legend()


def draw_heat_conv(fig, data):
    # Сравниваем конечную ошибку на последовательности всё более мелких сеток
    # и выводим наблюдаемый порядок сходимости обоих методов.
    rows, orders = data[5]
    a1 = fig.add_subplot(121); a2 = fig.add_subplot(122)
    nx = np.array([r[0] for r in rows])
    for i, nm in enumerate(("МКР", "МКЭ")):
        a1.loglog(LEN / nx, [r[2 + i] for r in rows], "o-", label=nm)
        a2.plot(nx[1:], orders[i], "o-", label=nm)
    a1.set(title="Ошибка при t = t_кон", xlabel="h (tau ~ h)", ylabel="max |ошибка|")
    a2.set(title="Наблюдаемый порядок", xlabel="Nx", ylabel="p")
    for a in (a1, a2):
        a.grid(alpha=.3); a.legend()


def save_all(ode, heat):
    # Формируем список графиков только для тех задач, которые были рассчитаны,
    # сохраняем каждый в PNG в текущую рабочую папку.
    from matplotlib.figure import Figure
    jobs = []
    if ode is not None:
        jobs += [("task1_solutions", draw_ode_solutions, ode), ("task1_errors", draw_ode_errors, ode),
                 ("task1_convergence", draw_ode_conv, ode)]
    if heat is not None:
        jobs += [("task2_profile", lambda f, d: draw_heat_profile(f, d, len(d[1]) // 2), heat),
                 ("task2_map", draw_heat_map, heat), ("task2_surface", draw_heat_surface, heat),
                 ("task2_errors", draw_heat_errors, heat), ("task2_convergence", draw_heat_conv, heat)]
    for name, fn, data in jobs:
        fig = Figure(figsize=(7, 4.5), layout="constrained")
        fn(fig, data)
        fig.savefig(f"{name}.png", dpi=150)
        print("сохранён", f"{name}.png")


# === Окно (Tkinter + Matplotlib) ===
def derivation_panel(parent, steps):
    # Создаёт прокручиваемую панель с русским текстом и формулами.
    # Формулы рендерятся Matplotlib в изображения, ссылки на PhotoImage
    # сохраняются в самом виджете, чтобы Tkinter не удалил их из памяти.
    import base64
    from io import BytesIO
    import tkinter as tk
    from tkinter import ttk
    from matplotlib.font_manager import FontProperties
    from matplotlib.mathtext import math_to_image

    panel = ttk.Frame(parent, padding=(12, 8))
    ttk.Label(panel, text="Ход решения", font=("TkDefaultFont", 13, "bold")).pack(anchor="w", pady=(0, 8))
    body = ttk.Frame(panel); body.pack(fill="both", expand=True)
    scroll = ttk.Scrollbar(body); scroll.pack(side="right", fill="y")
    class ImageText(tk.Text):
        photos: list[tk.PhotoImage]

    text = ImageText(body, width=46, wrap="word", borderwidth=0, padx=10, pady=8,
                     background="white", yscrollcommand=scroll.set)
    text.pack(side="left", fill="both", expand=True)
    scroll.configure(command=text.yview)
    text.tag_configure("h", font=("TkDefaultFont", 11, "bold"), spacing1=10, spacing3=4)
    text.tag_configure("b", spacing3=5)
    text.photos = []
    for head, expl, formulas in steps:
        text.insert("end", head + "\n", "h")
        text.insert("end", expl + "\n", "b")
        for fm in formulas:
            with BytesIO() as buf:
                math_to_image(fm, buf, prop=FontProperties(size=11), dpi=112, format="png", color="#17232e")
                ph = tk.PhotoImage(master=text, data=base64.b64encode(buf.getvalue()))
            text.photos.append(ph)
            text.image_create("end", image=ph, padx=4, pady=3)
            text.insert("end", "\n")
    text.configure(state="disabled")
    return panel


def canvas_page(notebook, label, draw, *args):
    # Создаёт вкладку с одной диаграммой и стандартной панелью управления:
    # масштабирование, перемещение и сохранение рисунка.
    from tkinter import ttk
    from matplotlib.backends._backend_tk import NavigationToolbar2Tk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    frame = ttk.Frame(notebook)
    notebook.add(frame, text=label)
    fig = Figure(figsize=(7, 5), dpi=100, layout="constrained")
    draw(fig, *args)
    canvas = FigureCanvasTkAgg(fig, master=frame)
    bar = NavigationToolbar2Tk(canvas, frame, pack_toolbar=False)
    bar.pack(side="bottom", fill="x")
    canvas.get_tk_widget().pack(fill="both", expand=True)
    return frame


def profile_page(notebook, data):
    # Вкладка профиля решения: ползунок выбирает временной слой,
    # после чего график перерисовывается для выбранного момента.
    import tkinter as tk
    from tkinter import ttk
    from matplotlib.backends._backend_tk import NavigationToolbar2Tk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    t = data[1]
    frame = ttk.Frame(notebook)
    notebook.add(frame, text="Профиль")
    fig = Figure(figsize=(7, 5), dpi=100, layout="constrained")
    canvas = FigureCanvasTkAgg(fig, master=frame)
    bar = NavigationToolbar2Tk(canvas, frame, pack_toolbar=False)
    controls = ttk.Frame(frame, padding=6)
    controls.pack(side="bottom", fill="x")
    bar.pack(side="bottom", fill="x")
    canvas.get_tk_widget().pack(fill="both", expand=True)
    label = ttk.Label(controls, width=14)

    def show(value):
        # Значение шкалы округляется до ближайшего индекса временной сетки.
        k = int(round(float(value)))
        fig.clear()
        draw_heat_profile(fig, data, k)
        label.configure(text=f"t = {t[k]:.4g} с")
        canvas.draw_idle()

    ttk.Label(controls, text="Момент времени").pack(side="left", padx=(0, 6))
    scale = ttk.Scale(controls, from_=0, to=len(t) - 1, command=show)
    scale.pack(side="left", fill="x", expand=True, padx=8)
    label.pack(side="left")
    scale.set(len(t) // 2)
    show(len(t) // 2)


def desktop_window(ode, heat):
    # Собирает главное окно: отдельная вкладка на каждую рассчитанную задачу,
    # в каждой вкладке — графики и пояснения к математическому методу.
    import tkinter as tk
    from tkinter import ttk
    root = tk.Tk()
    root.title("Расчётная работа, вариант 20")
    root.geometry("1400x850")
    tasks = ttk.Notebook(root, padding=6)
    tasks.pack(fill="both", expand=True)
    for data, title, steps in ((ode, "Задание 1 · ОДУ", ODE_STEPS), (heat, "Задание 2 · Теплопроводность", HEAT_STEPS)):
        if data is None:
            continue
        page = ttk.Frame(tasks)
        tasks.add(page, text=title)
        split = ttk.Panedwindow(page, orient="horizontal")
        split.pack(fill="both", expand=True)
        chart = ttk.Frame(split)
        split.add(chart, weight=3)
        split.add(derivation_panel(split, steps), weight=1)
        views = ttk.Notebook(chart)
        views.pack(fill="both", expand=True)
        if data is ode:
            canvas_page(views, "Решения", draw_ode_solutions, data)
            canvas_page(views, "Погрешности", draw_ode_errors, data)
            canvas_page(views, "Сходимость", draw_ode_conv, data)
        else:
            profile_page(views, data)
            canvas_page(views, "Карта", draw_heat_map, data)
            canvas_page(views, "Поверхность", draw_heat_surface, data)
            canvas_page(views, "Погрешности", draw_heat_errors, data)
            canvas_page(views, "Сходимость", draw_heat_conv, data)
    return root


def main():
    # Читает параметры командной строки, проверяет размеры сеток и запускает
    # выбранные расчёты. По запросу дополнительно строит PNG или GUI.
    p = argparse.ArgumentParser(description="Расчётная работа, вариант 20. Две задачи численными методами.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--task", choices=("1", "2", "all"), default="all", help="номер задания")
    p.add_argument("--n", type=int, default=TASK1_INTERVALS, help="интервалы в задании 1")
    p.add_argument("--nx", type=int, default=TASK2_X_INTERVALS, help="интервалы по x в задании 2")
    p.add_argument("--nt", type=int, default=TASK2_TIME_INTERVALS, help="интервалы по t в задании 2")
    p.add_argument("--gui", action="store_true", help="открыть окно с графиками и выводом")
    p.add_argument("--save", action="store_true", help="сохранить графики в PNG без окна")
    a = p.parse_args()
    if a.n < 3 or a.nx < 3 or a.nt < 1:
        p.error("--n >= 3, --nx >= 3, --nt >= 1")
    # Неиспользуемая задача получает None; это позволяет запускать только
    # первую или только вторую часть программы.
    ode = run_task1(a.n) if a.task in ("1", "all") else None
    heat = run_task2(a.nx, a.nt) if a.task in ("2", "all") else None
    if a.save:
        save_all(ode, heat)
    if a.gui:
        desktop_window(ode, heat).mainloop()


if __name__ == "__main__":
    main()
