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

COURANT = 0.8
T_END = 0.45

# Notebook cell 27
frequencies = np.arange(60, 211, 2, dtype=float)

# Compare unlined and representative lined configurations
settings = [
    (40, 0.8),
    (80, 0.8),
    (80, 0.4),
    (160, 0.8)
]

refinement = []

print(
    f"{'n':>5} {'C':>6} "
    f"{'Unlined (Pa)':>15} "
    f"{'Lined (Pa)':>15} "
    f"{'Attenuation (dB)':>18}"
)

for n, courant in settings:

    unlined, _ = frequency_response(
        n, frequencies,
        courant=courant
    )

    lined, _ = frequency_response(
        n, frequencies,
        length=0.3,
        center=0.6,
        courant=courant
    )

    attenuation = peak_attenuation(
        unlined, lined
    )

    refinement.append([
        n,
        courant,
        np.max(unlined),
        np.max(lined),
        attenuation
    ])

    print(
        f"{n:5d} {courant:6.2f} "
        f"{np.max(unlined):15.7f} "
        f"{np.max(lined):15.7f} "
        f"{attenuation:18.5f}"
    )

refinement = np.array(refinement)

# Notebook cell 30
N_DESIGN = 80

frequencies = np.arange(60, 211, 2, dtype=float)

# Unlined duct
P_unlined, P_previous = frequency_response(
    N_DESIGN,
    frequencies
)

# Three representative liner placements
centers = [0.6, 1.0, 1.4]

representative_length = 0.3

responses = {}

for center in centers:

    P_lined, P_old = frequency_response(
        N_DESIGN,
        frequencies,
        length=representative_length,
        center=center
    )

    responses[center] = P_lined

# Frequency response plot
plt.figure(figsize=(9, 5))

plt.plot(
    frequencies,
    P_unlined,
    color="black",
    linewidth=2,
    label="Unlined duct"
)

for center in centers:

    plt.plot(
        frequencies,
        responses[center],
        linewidth=1.8,
        label=f"Liner center = {center:.1f} m"
    )

plt.axvline(
    f1,
    color="gray",
    linestyle="--",
    alpha=0.7
)

plt.axvline(
    f2,
    color="gray",
    linestyle="--",
    alpha=0.7,
    label="Undamped natural frequencies"
)

plt.xlabel("Excitation frequency (Hz)")
plt.ylabel("Pressure amplitude (Pa)")
plt.title("Acoustic Frequency Response")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
save_figure("frequency_response")


# Attenuation at individual frequencies
plt.figure(figsize=(9, 5))

for center in centers:

    attenuation = 20 * np.log10(
        P_unlined / responses[center]
    )

    plt.plot(
        frequencies,
        attenuation,
        label=f"Liner center = {center:.1f} m"
    )

plt.axhline(
    0,
    color="black",
    linestyle="--"
)

plt.xlabel("Excitation frequency (Hz)")
plt.ylabel("Pressure attenuation (dB)")
plt.title("Frequency-Dependent Acoustic Attenuation")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
save_figure("frequency_attenuation")


# Peak response
peak_index = np.argmax(P_unlined)

print(
    "Maximum unlined pressure:",
    P_unlined[peak_index],
    "Pa"
)

print(
    "Frequency of maximum pressure:",
    frequencies[peak_index],
    "Hz"
)

first_mode = frequencies < 120

print(
    "First resonance peak:",
    frequencies[first_mode][
        np.argmax(P_unlined[first_mode])
    ],
    "Hz"
)

for center in centers:

    print(
        f"Center = {center:.1f} m:",
        f"{peak_attenuation(P_unlined, responses[center]):.3f} dB"
    )

# Check the decay of the initial transient
window_difference = (
    np.max(np.abs(P_unlined - P_previous))
    / np.max(P_unlined)
    * 100
)

print(
    "Difference between measurement windows:",
    window_difference,
    "%"
)

# Notebook cell 33
lengths = np.array([
    0.2, 0.3, 0.5, 0.7, 0.9, 1.1
])

centers = np.array([
    0.6, 1.0, 1.4
])

peak_pressure = np.zeros(
    (len(centers), len(lengths))
)

attenuation_results = np.zeros_like(
    peak_pressure
)

peak_frequency = np.zeros_like(
    peak_pressure
)

stability_results = np.zeros_like(
    peak_pressure
)

transient_results = np.zeros_like(
    peak_pressure
)

all_responses = {}

dx = L / N_DESIGN

nt = int(np.ceil(
    T_END / (COURANT * dx / c)
))

dt = T_END / nt

for i, center in enumerate(centers):

    for j, length in enumerate(lengths):

        P_lined, P_old = frequency_response(
            N_DESIGN,
            frequencies,
            length=length,
            center=center
        )

        all_responses[(i, j)] = P_lined

        peak_pressure[i, j] = np.max(P_lined)

        peak_frequency[i, j] = frequencies[
            np.argmax(P_lined)
        ]

        attenuation_results[i, j] = peak_attenuation(
            P_unlined,
            P_lined
        )

        # Check stability of each configuration
        A = build_A(
            N_DESIGN,
            length=length,
            center=center
        )

        eigenvalues = np.linalg.eigvals(A)

        stability_results[i, j] = np.max(
            np.abs(R(dt * eigenvalues))
        )

        # Check that initial transients have decayed
        transient_results[i, j] = (
            np.max(np.abs(P_lined - P_old))
            / np.max(P_lined)
            * 100
        )

        print(
            f"Center = {center:.1f} m, "
            f"Length = {length:.1f} m, "
            f"Peak = {peak_pressure[i,j]:.5f} Pa, "
            f"Attenuation = {attenuation_results[i,j]:.3f} dB"
        )

print("\nMaximum RK4 amplification magnitude:",
      np.max(stability_results))

print("All configurations stable:",
      np.all(stability_results <= 1))

print("Maximum measurement window difference:",
      np.max(transient_results), "%")
assert np.all(stability_results <= 1.0 + 1e-10)

# Notebook cell 34
# Maximum pressure versus liner length
plt.figure(figsize=(8, 5))

for i, center in enumerate(centers):

    plt.plot(
        lengths,
        peak_pressure[i],
        "o-",
        label=f"Center = {center:.1f} m"
    )

plt.axhline(
    np.max(P_unlined),
    color="black",
    linestyle="--",
    label="Unlined duct"
)

pressure_limit = (
    np.max(P_unlined) * 10**(-6/20)
)

plt.axhline(
    pressure_limit,
    color="red",
    linestyle=":",
    label="6 dB design requirement"
)

plt.xlabel("Liner length (m)")
plt.ylabel("Maximum pressure amplitude (Pa)")
plt.title("Effect of Liner Length and Placement")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
save_figure("peak_pressure_design")


# Peak attenuation versus liner length
plt.figure(figsize=(8, 5))

for i, center in enumerate(centers):

    plt.plot(
        lengths,
        attenuation_results[i],
        "o-",
        label=f"Center = {center:.1f} m"
    )

plt.axhline(
    6,
    color="black",
    linestyle="--",
    label="Design requirement"
)

plt.xlabel("Liner length (m)")
plt.ylabel("Reduction in peak pressure (dB)")
plt.title("Acoustic Attenuation Design Curves")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
save_figure("attenuation_design")

# Notebook cell 35
fig, ax = plt.subplots(figsize=(10, 4))

im = ax.imshow(
    attenuation_results,
    cmap="RdYlGn",
    aspect="auto",
    origin="lower",
    vmin=0,
    vmax=14
)

ax.set_xticks(
    np.arange(len(lengths))
)

ax.set_xticklabels(lengths)

ax.set_yticks(
    np.arange(len(centers))
)

ax.set_yticklabels(centers)

for i in range(len(centers)):

    for j in range(len(lengths)):

        value = attenuation_results[i, j]

        ax.text(
            j, i,
            f"{value:.2f}",
            ha="center",
            va="center",
            color="black"
        )

        if value >= 6:

            rectangle = plt.Rectangle(
                (j-0.5, i-0.5),
                1, 1,
                fill=False,
                edgecolor="black",
                linewidth=1.7
            )

            ax.add_patch(rectangle)

ax.set_xlabel("Liner length (m)")
ax.set_ylabel("Liner center location (m)")

ax.set_title(
    "Peak Pressure Attenuation by Liner Configuration"
)

fig.colorbar(
    im,
    ax=ax,
    label="Attenuation (dB)"
)

plt.tight_layout()
save_figure("design_heatmap")

# Notebook cell 36
x_plot = np.linspace(0, L, 1000)

fig, axes = plt.subplots(
    2, 1,
    figsize=(8, 6),
    sharex=True
)

for mode, ax in zip([1, 2], axes):

    phi = np.sin(
        mode * np.pi * x_plot / L
    )

    ax.plot(
        x_plot,
        phi,
        color="blue",
        linewidth=2
    )

    for center in [0.6, 1.0, 1.4]:

        ax.axvspan(
            center - 0.15,
            center + 0.15,
            alpha=0.18,
            color=(
                "orange"
                if center == 1.0
                else "green"
            )
        )

    ax.axhline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_ylabel("Normalized pressure")

    ax.set_title(
        f"Mode {mode}: "
        f"{mode*c/(2*L):.2f} Hz"
    )

    ax.grid(alpha=0.3)

axes[-1].set_xlabel(
    "Position along duct (m)"
)

plt.tight_layout()
save_figure("mode_shapes")

# Notebook cell 39
target = 6.0

acceptable = attenuation_results >= target

print("Configurations satisfying the design requirement:")

for i, center in enumerate(centers):

    for j, length in enumerate(lengths):

        if acceptable[i, j]:

            print(
                f"Center = {center:.1f} m, "
                f"Length = {length:.1f} m, "
                f"Attenuation = {attenuation_results[i,j]:.3f} dB"
            )

valid_lengths = np.any(
    acceptable,
    axis=0
)

if np.any(valid_lengths):

    j_min = np.flatnonzero(
        valid_lengths
    )[0]

    minimum_length = lengths[j_min]

    valid_centers = centers[
        acceptable[:, j_min]
    ]

    print("\nMinimum investigated acceptable length:")
    print(minimum_length, "m")

    print("Acceptable center locations:")
    print(valid_centers)

else:

    print("No investigated configuration meets the target.")

# Notebook cell 40
fine_frequencies = np.unique(
    np.concatenate([
        frequencies,
        np.arange(80, 94, 1),
        np.arange(165, 180, 1)
    ])
)

P_base_fine, _ = frequency_response(
    N_DESIGN,
    fine_frequencies
)

for center in [0.6, 1.0, 1.4]:

    for length in [0.2, 0.3]:

        P_fine, _ = frequency_response(
            N_DESIGN,
            fine_frequencies,
            length=length,
            center=center
        )

        reduction = peak_attenuation(
            P_base_fine,
            P_fine
        )

        print(
            f"Center = {center:.1f} m, "
            f"Length = {length:.1f} m, "
            f"Peak pressure = {np.max(P_fine):.6f} Pa, "
            f"Attenuation = {reduction:.3f} dB"
        )

# Independently refine the grid, time step and duration for the threshold cases.
finer = fine_frequencies
P_base_high, P_base_high_old = frequency_response(160, finer, courant=0.4, tf=0.60)
refined_designs = {}
for length, center in [(0.2, 0.6), (0.3, 0.6), (0.2, 1.4), (0.3, 1.4), (0.9, 1.0), (1.1, 1.0)]:
    P_high, P_high_old = frequency_response(160, finer, length=length, center=center, courant=0.4, tf=0.60)
    reduction = peak_attenuation(P_base_high, P_high)
    refined_designs[(length, center)] = reduction
    drift = 100*np.max(np.abs(P_high-P_high_old))/np.max(P_high)
    print(f"Refined n=160: length={length:.1f}, center={center:.1f}, attenuation={reduction:.4f} dB, window change={drift:.4f}%")

# Notebook cell 43
strengths = np.array([
    125, 187.5, 250, 312.5, 375
])

sensitivity_results = []

for strength in strengths:

    P_lined, _ = frequency_response(
        N_DESIGN,
        frequencies,
        length=0.3,
        center=0.6,
        strength=strength
    )

    attenuation = peak_attenuation(
        P_unlined,
        P_lined
    )

    sensitivity_results.append(attenuation)

    print(
        f"Additional damping = {strength:7.1f} 1/s, "
        f"Attenuation = {attenuation:.3f} dB"
    )

plt.figure(figsize=(8, 4))

plt.plot(
    strengths,
    sensitivity_results,
    "o-"
)

plt.axhline(
    6,
    color="black",
    linestyle="--",
    label="Design requirement"
)

plt.axvline(
    betaL,
    color="gray",
    linestyle=":",
    label="Nominal damping coefficient"
)

plt.xlabel("Additional liner damping (1/s)")
plt.ylabel("Reduction in peak pressure (dB)")
plt.title("Sensitivity to Liner Damping Effectiveness")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
save_figure("damping_sensitivity")

# Check stability for every additional damping value.
for strength in strengths:
    eigenvalues = np.linalg.eigvals(build_A(N_DESIGN, length=0.3, center=0.6, strength=strength))
    amplification = np.max(np.abs(R(dt*eigenvalues)))
    print(f"Strength {strength:6.1f} 1/s: maximum |R| = {amplification:.8f}")
    assert amplification <= 1.0 + 1e-10

# Notebook cell 45
# Confirm the transient tolerance for the sensitivity study.
print('Sensitivity window checks:')
for b in strengths:
    p, prev = frequency_response(N_DESIGN, frequencies,
                                  length=0.3, center=0.6, strength=b)
    drift = 100*np.max(np.abs(p-prev))/np.max(p)
    print(b, peak_attenuation(P_unlined, p), drift)
    assert drift < 1.0

# Confirm absolute stability on the finer grid and smaller time step.
print('Refined stability checks:')
dt_high = 0.60/int(np.ceil(0.60/(0.4*(L/160)/c)))
for le, ce in [(0,1),(.2,.6),(.3,.6),(.2,1.4),(.3,1.4),(.9,1),(1.1,1)]:
    amp = np.max(np.abs(R(dt_high*np.linalg.eigvals(build_A(160,length=le,center=ce)))))
    print(le, ce, amp)
    assert amp <= 1.0 + 1e-10
