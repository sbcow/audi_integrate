import numpy as np

def rk78_t(f, t0, y0, th):
    """
    Fixed-step Runge-Kutta-Fehlberg 7(8) integrator.

    Parameters
    ----------
    f : callable
        RHS of the ODE, f(t, y), returning an array with the same
        shape as y.

    t0 : float
        Initial time. Must satisfy th[0] == t0.

    y0 : array_like
        Initial state.

    th : array_like
        Monotonically increasing or decreasing array of time points.
        The method uses th[n+1] - th[n] as the step size.

    Returns
    -------
    y : ndarray
        Solution array with shape (len(th), len(y0)).
        y[n] corresponds to th[n].
    """

    t = th

    # Allow either forward or backward integration, but require
    # a consistent direction.
    dt = np.diff(t)

    if len(dt) > 0:
        if np.any(dt == 0):
            raise ValueError("Time points in th must be distinct.")

        if not (np.all(dt > 0) or np.all(dt < 0)):
            raise ValueError(
                "th must be strictly monotonic."
            )

    # RKF 7(8), 13 stages.
    #
    # alpha = c_i
    c = np.array([
        0.0,
        2/27,
        1/9,
        1/6,
        5/12,
        1/2,
        5/6,
        1/6,
        2/3,
        1/3,
        1.0,
        0.0,
        1.0,
    ])

    # Butcher matrix A.
    A = np.zeros((13, 13), dtype=float)

    A[1, 0] = 2/27

    A[2, 0] = 1/36
    A[2, 1] = 1/12

    A[3, 0] = 1/24
    A[3, 2] = 1/8

    A[4, 0] = 5/12
    A[4, 1] = -25/16
    A[4, 2] = 25/16

    A[5, 0] = 1/20
    A[5, 3] = 1/4
    A[5, 4] = 1/5

    A[6, 0] = -25/108
    A[6, 3] = 125/108
    A[6, 4] = -65/27
    A[6, 5] = 125/54

    A[7, 0] = 31/300
    A[7, 4] = 61/225
    A[7, 5] = -2/9
    A[7, 6] = 13/900

    A[8, 0] = 2
    A[8, 3] = -53/6
    A[8, 4] = 704/45
    A[8, 5] = -107/9
    A[8, 6] = 67/90
    A[8, 7] = 3

    A[9, 0] = -91/108
    A[9, 3] = 23/108
    A[9, 4] = -976/135
    A[9, 5] = 311/54
    A[9, 6] = -19/60
    A[9, 7] = 17/6
    A[9, 8] = -1/12

    A[10, 0] = 2383/4100
    A[10, 3] = -341/164
    A[10, 4] = 4496/1025
    A[10, 5] = -301/82
    A[10, 6] = 2133/4100
    A[10, 7] = 45/82
    A[10, 8] = 45/164
    A[10, 9] = 18/41

    A[11, 0] = 3/205
    A[11, 5] = -6/41
    A[11, 6] = -3/205
    A[11, 7] = -3/41
    A[11, 8] = 3/41
    A[11, 9] = 6/41

    A[12, 0] = -1777/4100
    A[12, 3] = -341/164
    A[12, 4] = 4496/1025
    A[12, 5] = -289/82
    A[12, 6] = 2193/4100
    A[12, 7] = 51/82
    A[12, 8] = 33/164
    A[12, 9] = 12/41
    A[12, 11] = 1

    # 7th-order solution.
    b7 = np.array([
        41/840,
        0,
        0,
        0,
        0,
        34/105,
        9/35,
        9/35,
        9/280,
        9/280,
        41/840,
        0,
        0,
    ])

    # 8th-order solution.
    b8 = np.array([
        0,
        0,
        0,
        0,
        0,
        34/105,
        9/35,
        9/35,
        9/280,
        9/280,
        0,
        41/840,
        41/840,
    ])

    # float at least, so integer initial conditions are not truncated; object stays object
    dtype = np.result_type(np.asarray(y0), float)
    y = np.empty((len(t), np.size(y0)), dtype=dtype)
    y[0] = y0

    for n, h in enumerate(dt):

        k = np.empty((13, np.size(y0)), dtype=dtype)

        # Stage 1.
        k[0] = f(t[n], y[n])

        # Stages 2...13.
        for i in range(1, 13):
            y_stage = y[n] + h * (A[i, :i] @ k[:i])
            k[i] = f(t[n] + c[i] * h, y_stage)

        # Use the 8th-order solution.
        y[n + 1] = y[n] + h * (b8 @ k)

    return y

def rk4_t(f, t0, y0, th):
    """
    Classic 4th-order Runge-Kutta integrator with fixed step sizes.

    Args:
        f: Function to integrate (dy/dt = f(t, y)).
        t0: Initial time.
        y0: Initial state vector.
        th: Array of time steps.

    Returns:
        y: Array of state vectors at each time step.
    """
    t = th
    timesteps = [(th[i + 1] - th[i]).item() for i in range(len(th) - 1)]
    y = np.array([[type(y0[0])] * np.size(y0)] * (len(t)))
    y[0] = y0
    for n in range(len(t) - 1):
        # start_time = time.time()
        h = timesteps[n]
        xi1 = y[n]
        f1 = f(t[n], xi1)
        xi2 = y[n] + (h / 2.0) * f1
        f2 = f(t[n] + h / 2.0, xi2)
        xi3 = y[n] + (h / 2.0) * f2
        f3 = f(t[n] + h / 2.0, xi3)
        xi4 = y[n] + h * f3
        f4 = f(t[n + 1], xi4)
        y[n + 1] = y[n] + (h / 6.0) * (f1 + 2 * f2 + 2 * f3 + f4)
    return y

def euler(f, t0, y0, th):
    """
    Euler's method

    Args:
        f: Function to integrate (dy/dt = f(t, y)).
        t0: Initial time.
        y0: Initial state vector.
        th: Array of time steps.

    Returns:
        y: Array of state vectors at each time step.
    """
    t = th
    timesteps = [(th[i + 1] - th[i]).item() for i in range(len(th) - 1)]
    y = np.array([[type(y0[0])] * np.size(y0)] * (len(t)))
    y[0] = y0
    for n in range(len(t) - 1):
        h = timesteps[n]
        y[n+1] = y[n] + h * f(t[n], y[n])
    return y
