# AE 370 Group Project 2 — Engine Duct Acoustics

**Acoustic Wave Propagation and Attenuation in an Aircraft Engine Duct**  
University of Illinois Urbana-Champaign · Fall 2026

## Overview
This project investigates how excitation frequency, liner length, placement, and damping effectiveness affect pressure oscillations in an idealized one-dimensional engine duct. The IBVP is solved with second-order centered finite differences, the method of lines, and a custom fourth-order Runge–Kutta integrator. Harmonic amplitudes are estimated with least squares. The 6 dB design target and physical parameters are study assumptions, not validated engine performance or certification requirements.

## Repository organization
| Path | Contents |
| --- | --- |
| `notebooks/AE370_Group_Project_2.ipynb` | Original self-contained project notebook, derivations, and saved outputs |
| `src/acoustic_model.py` | Model parameters, spatial discretization, RK4, and response functions |
| `scripts/run_verification.py` | Model plots, stability, spatial and temporal convergence, manufactured solution |
| `scripts/run_results.py` | Grid/time-step refinement, frequency response, parametric design, sensitivity, and stability checks |
| `figures/` | Saved notebook figures; scripts regenerate PNG files |
| `results/saved_notebook_output.txt` | Printed results extracted from the uploaded notebook |
| `requirements.txt` | Python dependencies |

## Reproduce in Google Colab
Open the notebook from the repository using Colab's GitHub tab, or download it and upload it to Colab. Select **Runtime → Run all**. NumPy, SciPy, and Matplotlib are required; no external data files are needed. The full frequency sweeps and finer-grid simulations are the most computationally expensive steps.

## Reproduce locally
From the repository root, using Python 3:

```bash
python -m pip install -r requirements.txt
python -m scripts.run_verification
python -m scripts.run_results
```

Each script can run independently. Figures are written to `figures/`; numeric results are printed to the console. No built-in ODE integrator is used.

## References and contributions
See Sections 9–12 of the notebook for contributions, reproducibility, AI acknowledgment, and references. The separate LaTeX report is the graded submission; link this repository in that report. Confirm that contribution descriptions and the AI acknowledgment accurately reflect the group's work before submission.
