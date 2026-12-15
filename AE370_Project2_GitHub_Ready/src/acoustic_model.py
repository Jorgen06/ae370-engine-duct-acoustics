"""Numerical model and RK4 solver extracted from the project notebook."""

import numpy as np
import matplotlib.pyplot as plt

from scipy.sparse import diags

# Model parameters
L = 2.0
c = 343.0

beta0 = 20.0
betaL = 250.0

xs = 0.25
sigma = 0.08
xr = 1.60

S0 = 1e5


def damping(x, length=0.0, center=1.0, strength=betaL):
    """Spatial damping coefficient, in 1/s."""

    beta = beta0 * np.ones_like(x)

    if length > 0:

        r = 2 * (x - center) / length
        mask = np.abs(r) < 1

        beta[mask] += strength * np.cos(
            np.pi * r[mask] / 2
        )**4

    return beta


def source_profile(x):
    """Spatial distribution of the acoustic source."""

    return (
        S0
        * np.exp(-0.5 * ((x - xs) / sigma)**2)
        * np.sin(np.pi * x / L)
    )


def source(x, t, frequency):
    """Time-dependent acoustic excitation."""

    return source_profile(x) * np.sin(
        2 * np.pi * frequency * t
    )


# Undamped natural frequencies
f1 = c / (2 * L)
f2 = 2 * f1

def grid(n):
    """Construct the interior spatial grid and FD matrix."""

    dx = L / n

    x = np.linspace(0, L, n + 1)[1:-1]

    m = n - 1

    Dxx = diags(
        [
            np.ones(m - 1),
            -2 * np.ones(m),
            np.ones(m - 1)
        ],
        offsets=[-1, 0, 1],
        format="csr"
    ) / dx**2

    return x, dx, Dxx


def build_A(n, length=0.0, center=1.0, strength=betaL):
    """Construct the first-order method-of-lines matrix."""

    x, dx, Dxx = grid(n)

    m = n - 1

    B = np.diag(
        damping(x, length, center, strength)
    )

    A = np.block([
        [np.zeros((m, m)), np.eye(m)],
        [c**2 * Dxx.toarray(), -2 * B]
    ])

    return A


def make_rhs(n, beta, forcing):
    """Return the right-hand side of the semi-discrete IVP."""

    x, dx, Dxx = grid(n)

    m = n - 1

    beta = np.asarray(beta)

    def rhs(t, u):

        p = u[:m]
        v = u[m:]

        # Allow either one state vector or multiple
        # independent frequency cases stored as columns.
        b = beta[:, None] if p.ndim == 2 else beta

        dpdt = v

        dvdt = (
            c**2 * (Dxx @ p)
            - 2 * b * v
            + forcing(t)
        )

        return np.concatenate(
            (dpdt, dvdt), axis=0
        )

    return rhs


def rk4_step(rhs, t, u, dt):
    """Advance the state through one RK4 time step."""

    y1 = rhs(t, u)

    y2 = rhs(
        t + dt / 2,
        u + dt * y1 / 2
    )

    y3 = rhs(
        t + dt / 2,
        u + dt * y2 / 2
    )

    y4 = rhs(
        t + dt,
        u + dt * y3
    )

    return u + dt / 6 * (
        y1 + 2*y2 + 2*y3 + y4
    )


def integrate(rhs, u0, tf, dt):
    """Integrate a first-order IVP using RK4."""

    nt = int(np.ceil(tf / dt - 1e-10))

    dt = tf / nt

    t = np.linspace(0, tf, nt + 1)

    u = np.zeros((nt + 1, len(u0)))

    u[0] = u0

    for k in range(nt):

        u[k + 1] = rk4_step(
            rhs,
            t[k],
            u[k],
            dt
        )

    return t, u

def R(z):
    """RK4 absolute stability function."""

    return (
        1 + z + z**2 / 2
        + z**3 / 6 + z**4 / 24
    )


def exact_mode(x, t, mode, beta, omega=None):
    """Exact pressure and pressure-rate for one damped mode."""

    if omega is None:
        omega = mode * np.pi * c / L

    omega_d = np.sqrt(omega**2 - beta**2)

    phi = np.sin(mode * np.pi * x / L)

    p = (
        np.exp(-beta * t)
        * (
            np.cos(omega_d * t)
            + beta / omega_d * np.sin(omega_d * t)
        )
        * phi
    )

    v = (
        -np.exp(-beta * t)
        * omega**2 / omega_d
        * np.sin(omega_d * t)
        * phi
    )

    return p, v


def grid_norm(error, dx):
    """Discrete spatial L2 norm from Lecture 14."""

    return np.sqrt(dx * np.sum(error**2))


def frequency_response(
    n,
    frequencies,
    length=0.0,
    center=1.0,
    strength=betaL,
    courant=0.8,
    tf=0.45,
    window=0.10
):
    """Calculate acoustic pressure amplitude for each frequency."""

    x, dx, Dxx = grid(n)

    m = n - 1

    frequencies = np.atleast_1d(frequencies)

    omega = 2 * np.pi * frequencies

    beta = damping(
        x, length, center, strength
    )

    spatial_source = source_profile(x)[:, None]

    def forcing(t):

        return spatial_source * np.sin(omega * t)

    rhs = make_rhs(n, beta, forcing)

    # Initial state for each independent frequency
    u = np.zeros((2*m, len(frequencies)))

    # Time discretization
    nt = int(np.ceil(
        tf / (courant * dx / c)
    ))

    dt = tf / nt

    # Sensor location
    sensor_index = np.argmin(np.abs(x - xr))

    if not np.isclose(x[sensor_index], xr):

        raise ValueError(
            "Choose a grid containing the sensor location."
        )

    times = []
    pressures = []

    # Time integration using the same RK4 method
    for k in range(nt):

        u = rk4_step(
            rhs, k*dt, u, dt
        )

        t = (k + 1) * dt

        # Store the final two measurement windows
        if t > tf - 2*window:

            times.append(t)

            pressures.append(
                u[sensor_index].copy()
            )

    times = np.array(times)

    pressures = np.array(pressures)

    # Least-squares harmonic amplitude
    def fit_amplitude(mask):

        amplitudes = []

        for i, w in enumerate(omega):

            X = np.column_stack([
                np.sin(w * times[mask]),
                np.cos(w * times[mask])
            ])

            coefficients = np.linalg.lstsq(
                X,
                pressures[mask, i],
                rcond=None
            )[0]

            amplitude = np.sqrt(
                coefficients[0]**2
                + coefficients[1]**2
            )

            amplitudes.append(amplitude)

        return np.array(amplitudes)

    recent = times > tf - window

    previous = times <= tf - window

    amplitudes = fit_amplitude(recent)

    previous_amplitudes = fit_amplitude(previous)

    return amplitudes, previous_amplitudes


def peak_attenuation(unlined, lined):
    """Reduction in maximum sampled pressure amplitude, in dB."""

    return 20 * np.log10(
        np.max(unlined) / np.max(lined)
    )
