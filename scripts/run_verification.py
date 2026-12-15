"""Reproduce project calculations and figures from the repository root."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from src.acoustic_model import *

FIGURES = Path(__file__).resolve().parents[1] / "figures"
FIGURES.mkdir(exist_ok=True)

def save_figure(name):
    plt.savefig(FIGURES / (name + ".png"), dpi=180, bbox_inches="tight")
    plt.close()



# Notebook cell 4
x_plot = np.linspace(0, L, 1000)

plt.figure(figsize=(8, 4))

for center in [0.6, 1.0, 1.4]:

    plt.plot(
        x_plot,
        damping(x_plot, length=0.5, center=center),
        label=f"Liner center = {center:.1f} m"
    )

plt.axhline(
    beta0,
    color="black",
    linestyle="--",
    label="Unlined duct"
)

plt.axvline(
    xs,
    color="gray",
    linestyle=":",
    label="Excitation location"
)

plt.axvline(
    xr,
    color="red",
    linestyle=":",
    label="Pressure sensor"
)

plt.xlabel("Position, x (m)")
plt.ylabel("Damping coefficient (1/s)")
plt.title("Spatial Distribution of Acoustic Damping")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
save_figure("damping_distribution")


plt.figure(figsize=(8, 3))

plt.plot(x_plot, source_profile(x_plot) / S0)

plt.xlabel("Position, x (m)")
plt.ylabel("Normalized excitation")
plt.title("Spatial Distribution of Acoustic Excitation")
plt.grid(alpha=0.3)
plt.tight_layout()
save_figure("source_distribution")

# Notebook cell 13
n = 80

COURANT = 0.8
T_END = 0.45

dx = L / n

nt = int(np.ceil(
    T_END / (COURANT * dx / c)
))

dt = T_END / nt

# Compute eigenvalues
lam_unlined = np.linalg.eigvals(
    build_A(n)
)

lam_lined = np.linalg.eigvals(
    build_A(n, length=0.5, center=0.6)
)

z_unlined = dt * lam_unlined
z_lined = dt * lam_lined

print(f"Number of subintervals: {n}")
print(f"Spatial step: {dx:.6f} m")
print(f"Time step: {dt:.8f} s")

print(
    "Maximum |R(z)|, unlined:",
    np.max(np.abs(R(z_unlined)))
)

print(
    "Maximum |R(z)|, lined:",
    np.max(np.abs(R(z_lined)))
)

# Construct the absolute stability region
real = np.linspace(-3.5, 1, 500)
imag = np.linspace(-3.5, 3.5, 500)

X, Y = np.meshgrid(real, imag)

Z = X + 1j * Y

plt.figure(figsize=(7, 6))

plt.contourf(
    X, Y, np.abs(R(Z)),
    levels=[0, 1],
    colors=["lightblue"],
    alpha=0.6
)

plt.contour(
    X, Y, np.abs(R(Z)),
    levels=[1],
    colors="black"
)

plt.scatter(
    z_unlined.real,
    z_unlined.imag,
    s=15,
    label="Unlined duct"
)

plt.scatter(
    z_lined.real,
    z_lined.imag,
    s=15,
    marker="x",
    label="Lined duct"
)

plt.axhline(0, color="gray", linewidth=0.8)
plt.axvline(0, color="gray", linewidth=0.8)

plt.xlabel(r"Re($\lambda\Delta t$)")
plt.ylabel(r"Im($\lambda\Delta t$)")
plt.title("RK4 Absolute Stability Region")
plt.legend()
plt.axis("equal")
plt.grid(alpha=0.3)
plt.tight_layout()
save_figure("rk4_stability")

# Notebook cell 17
# Spatial convergence parameters
n_values = np.array([20, 40, 80, 160])

mode = 3

tf_test = 0.013

dt_test = 0.000005

space_errors = []

for n in n_values:

    x, dx, Dxx = grid(n)

    p0 = np.sin(mode * np.pi * x / L)

    v0 = np.zeros(n - 1)

    u0 = np.concatenate((p0, v0))

    rhs = make_rhs(
        n,
        np.full_like(x, beta0),
        lambda t: np.zeros_like(x)
    )

    t, u = integrate(
        rhs, u0, tf_test, dt_test
    )

    p_num = u[-1, :n-1]

    p_exact, _ = exact_mode(
        x, tf_test, mode, beta0
    )

    error = grid_norm(
        p_num - p_exact, dx
    )

    space_errors.append(error)

space_errors = np.array(space_errors)

dx_values = L / n_values

space_order = np.log2(
    space_errors[:-1] / space_errors[1:]
)

print(f"{'n':>6} {'dx (m)':>12} {'Error':>14} {'Order':>10}")

for i, n in enumerate(n_values):

    order = (
        "---" if i == 0
        else f"{space_order[i-1]:.4f}"
    )

    print(
        f"{n:6d} {dx_values[i]:12.6f} "
        f"{space_errors[i]:14.6e} {order:>10}"
    )


plt.figure(figsize=(7, 5))

plt.loglog(
    dx_values,
    space_errors,
    "o-",
    label="Finite difference error"
)

plt.loglog(
    dx_values,
    space_errors[0]
    * (dx_values / dx_values[0])**2,
    "k--",
    label=r"$O(\Delta x^2)$"
)

plt.xlabel(r"Spatial step, $\Delta x$ (m)")
plt.ylabel(r"Discrete $L^2$ error")
plt.title("Spatial Convergence")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
save_figure("spatial_convergence")

# Notebook cell 20
n_time = 40

mode_time = 10

tf_time = 0.012

x, dx, Dxx = grid(n_time)

omega_h = (
    2 * c / dx
    * np.sin(mode_time * np.pi / (2 * n_time))
)

p0 = np.sin(mode_time * np.pi * x / L)

v0 = np.zeros(n_time - 1)

u0 = np.concatenate((p0, v0))

rhs = make_rhs(
    n_time,
    np.full_like(x, beta0),
    lambda t: np.zeros_like(x)
)

p_exact, v_exact = exact_mode(
    x, tf_time, mode_time, beta0,
    omega=omega_h
)

nt_values = np.array([
    80, 160, 320, 640, 1280
])

dt_values = tf_time / nt_values

time_errors = []

for dt in dt_values:

    t, u = integrate(
        rhs, u0, tf_time, dt
    )

    p_num = u[-1, :n_time-1]

    v_num = u[-1, n_time-1:]

    error = np.sqrt(
        dx * np.sum(
            (p_num - p_exact)**2
            + ((v_num - v_exact) / omega_h)**2
        )
    )

    time_errors.append(error)

time_errors = np.array(time_errors)

time_order = np.log2(
    time_errors[:-1] / time_errors[1:]
)

print(f"{'dt (s)':>14} {'Error':>14} {'Order':>10}")

for i, dt in enumerate(dt_values):

    order = (
        "---" if i == 0
        else f"{time_order[i-1]:.4f}"
    )

    print(
        f"{dt:14.6e} "
        f"{time_errors[i]:14.6e} {order:>10}"
    )


plt.figure(figsize=(7, 5))

plt.loglog(
    dt_values,
    time_errors,
    "o-",
    label="RK4 error"
)

plt.loglog(
    dt_values,
    time_errors[0]
    * (dt_values / dt_values[0])**4,
    "k--",
    label=r"$O(\Delta t^4)$"
)

plt.xlabel(r"Time step, $\Delta t$ (s)")
plt.ylabel("Scaled state error")
plt.title("Temporal Convergence of RK4")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
save_figure("temporal_convergence")

# Notebook cell 23
n_values = np.array([20, 40, 80, 160])

k_wave = 3 * np.pi / L

omega = 2 * np.pi * 120

tf = 0.013
dt = 0.000005

manufactured_errors = []

for n in n_values:

    x, dx, Dxx = grid(n)

    phi = np.sin(k_wave * x)

    beta = damping(
        x,
        length=0.5,
        center=0.6
    )

    def manufactured_source(t):

        return (
            (c**2 * k_wave**2 - omega**2)
            * phi * np.sin(omega * t)

            + 2 * beta * omega
            * phi * np.cos(omega * t)
        )

    rhs = make_rhs(
        n, beta, manufactured_source
    )

    p0 = np.zeros(n - 1)

    v0 = omega * phi

    u0 = np.concatenate((p0, v0))

    t, u = integrate(
        rhs, u0, tf, dt
    )

    p_num = u[-1, :n-1]

    p_exact = phi * np.sin(omega * tf)

    error = grid_norm(
        p_num - p_exact, dx
    )

    manufactured_errors.append(error)

manufactured_errors = np.array(
    manufactured_errors
)

orders = np.log2(
    manufactured_errors[:-1]
    / manufactured_errors[1:]
)

print("Manufactured solution errors:")

for n, error in zip(
    n_values, manufactured_errors
):

    print(f"n = {n:3d}, error = {error:.6e}")

print("Observed orders:", orders)

plt.figure(figsize=(7, 5))

plt.loglog(
    L / n_values,
    manufactured_errors,
    "o-",
    label="Manufactured solution error"
)

plt.loglog(
    L / n_values,
    manufactured_errors[0]
    * (n_values[0] / n_values)**2,
    "k--",
    label=r"$O(\Delta x^2)$"
)

plt.xlabel(r"Spatial step, $\Delta x$ (m)")
plt.ylabel("Error")
plt.title("Verification with Variable Damping and Forcing")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
save_figure("manufactured_solution")
