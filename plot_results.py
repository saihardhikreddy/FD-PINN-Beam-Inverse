"""
Vibration Field Visualizer for Frequency-Domain PINN Beam Inverse Solver

Loads predicted real and imaginary beam displacement components (ur, ui),
computes overall displacement magnitude, and produces publication-quality field plots.

FD-PINN_Optimized.py predicts on a grid of 101 beam positions (0..L) times 41
frequencies (0..fmax) and saves it flattened row by row (one row per frequency),
so the files are reshaped back to (frequency, position) here before plotting.
"""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent

# Must match the prediction grid in FD-PINN_Optimized.py.
L = 10.0      # beam length
FMAX = 0.5    # highest frequency
NX = 101      # beam positions
NF = 41       # frequencies

# How far a sensor frequency may sit from a grid frequency and still count as on it. It was
# 1e-9, below float32 rounding: a readings file saved in single precision (0.3375 is stored as
# 0.33750000596...) was refused as off the grid. The grid step is 0.0125, so 1e-6 is still tight.
FREQ_TOL = 1e-6


def load_field(path: Path, nf: int = NF, nx: int = NX) -> np.ndarray:
    """A flattened prediction file as an (nf, nx) array: rows are frequencies."""
    values = np.loadtxt(path).ravel()
    if values.size != nf * nx:
        raise ValueError(f"{path.name} has {values.size} values, expected {nf} x {nx} = {nf * nx}")
    bad = np.count_nonzero(~np.isfinite(values))
    if bad:
        # A run whose loss blew up saves NaN/inf predictions; the plot then came out blank and the
        # sensor fit printed "RMSE nan" with no hint why.
        raise ValueError(f"{path.name} has {bad} NaN or infinite values (did training diverge?)")
    return values.reshape(nf, nx)


# Order of the loss terms in loss.dat, as compiled in FD-PINN_Optimized.py: the two PDE residuals,
# the two sensor-data fits (PointSetBC), then the four boundary conditions.
LOSS_TERMS = ["PDE (real)", "PDE (imag)", "sensor data (real)", "sensor data (imag)",
              "BC u_r = 0", "BC u_i = 0", "BC u_r'' = 0", "BC u_i'' = 0"]


def loss_breakdown(path: Path) -> dict:
    """Training loss per term at the first and last logged step of DeepXDE's loss.dat.

    Each row of loss.dat is: step, the weighted training loss of every term, then the same for
    the test set. Returns {"steps": (first, last), "terms": {name: (first, last)}, "total": (first, last),
    "diverged": None or (step, [terms])}.
    """
    rows = np.loadtxt(path, ndmin=2)
    n = len(LOSS_TERMS)
    if rows.size == 0:
        # An empty file used to come back as "-1 loss columns".
        raise ValueError(f"{path.name} has no logged steps")
    if rows.shape[1] < 1 + n:
        raise ValueError(f"{path.name} has {rows.shape[1] - 1} loss columns, expected at least {n}")
    first, last = rows[0, 1:1 + n], rows[-1, 1:1 + n]
    # A diverged run logs nan/inf from some step on, and the breakdown then read "nan -> nan" for
    # every term with no hint when it happened or which term went first.
    blown = np.flatnonzero(~np.isfinite(rows[:, 1:1 + n]).all(axis=1))
    diverged = None
    if blown.size:
        row = rows[blown[0], 1:1 + n]
        diverged = (int(rows[blown[0], 0]), [name for name, v in zip(LOSS_TERMS, row) if not np.isfinite(v)])
    return {
        "steps": (int(rows[0, 0]), int(rows[-1, 0])),
        "terms": {name: (float(a), float(b)) for name, a, b in zip(LOSS_TERMS, first, last)},
        "total": (float(first.sum()), float(last.sum())),
        "diverged": diverged,  # (first step with a NaN/inf term, [those terms]) or None
    }


def print_loss_breakdown(path: Path) -> None:
    info = loss_breakdown(path)
    s0, s1 = info["steps"]
    print(f"Training loss by term (step {s0} -> step {s1}):")
    for name, (a, b) in info["terms"].items():
        print(f"  {name:<20} {a:>12.4g} -> {b:.4g}")
    print(f"  {'total':<20} {info['total'][0]:>12.4g} -> {info['total'][1]:.4g}")
    if info["diverged"]:
        step, terms = info["diverged"]
        print(f"  Training diverged: {', '.join(terms)} became NaN or infinite at step {step}")


def sensor_fit(data_path: Path, ur: np.ndarray, ui: np.ndarray) -> dict:
    """How well the predicted field reproduces the sensor readings it was trained on.

    data_inverse.txt has one reading per row: position x, frequency f, u_r, u_i. Each is
    compared with the prediction at the same frequency row, interpolated along the beam.
    Returns the RMSE and the largest error of each component, and the number of readings.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)   # numpy's "input contained no data"
        # ndmin=2, not atleast_2d: a one-column file (four numbers, one per line) came back as a
        # single row and was read as one reading with four columns instead of refused.
        data = np.loadtxt(data_path, ndmin=2)
    if data.size == 0:
        # An empty (or comment-only) file used to be reported as "needs 4 columns, found 0",
        # which sends you looking for a column problem instead of a missing export.
        raise ValueError(f"{data_path.name} has no sensor readings")
    if data.shape[1] < 4:
        raise ValueError(f"{data_path.name} needs 4 columns (x, f, u_r, u_i), found {data.shape[1]}")
    bad = np.flatnonzero(~np.isfinite(data[:, :4]).all(axis=1))
    if bad.size:
        # A blank cell ("nan") passed both checks below, since every comparison with NaN is
        # false, and the report then said "RMSE nan" with no hint which reading was at fault.
        raise ValueError(f"sensor reading {bad[0] + 1} has a NaN or infinite value")
    nf, nx = ur.shape
    outside = data[(data[:, 0] < 0) | (data[:, 0] > L), 0]
    if outside.size:
        # np.interp would quietly compare it with the prediction at the nearest end of the beam.
        raise ValueError(f"a sensor position ({outside[0]:g}) is off the {L:g}-long beam")
    x = np.linspace(0, L, nx)
    f = np.linspace(0, FMAX, nf)
    rows = np.abs(f[:, None] - data[:, 1]).argmin(axis=0)
    off_grid = np.abs(f[rows] - data[:, 1]).max()
    if off_grid > FREQ_TOL:
        raise ValueError(f"a sensor frequency is {off_grid:.3g} away from the prediction grid")
    pred_r = np.array([np.interp(xi, x, ur[r]) for xi, r in zip(data[:, 0], rows)])
    pred_i = np.array([np.interp(xi, x, ui[r]) for xi, r in zip(data[:, 0], rows)])
    err_r, err_i = pred_r - data[:, 2], pred_i - data[:, 3]
    return {
        "n": len(data),
        "rmse": (float(np.sqrt(np.mean(err_r ** 2))), float(np.sqrt(np.mean(err_i ** 2)))),
        "max_error": (float(np.abs(err_r).max()), float(np.abs(err_i).max())),
        # Where each worst error is, as (x, f): one bad sensor and a field that is off everywhere
        # give the same RMSE, but only the first points at a single reading to re-check.
        "worst_at": tuple((float(data[k, 0]), float(data[k, 1]))
                          for k in (int(np.abs(err_r).argmax()), int(np.abs(err_i).argmax()))),
        "peak_reading": float(np.abs(data[:, 2:4]).max()),
    }


def print_sensor_fit(data_path: Path, output_dir: Path = SCRIPT_DIR) -> None:
    ur = load_field(output_dir / "ur_pred_optimized.txt")
    ui = load_field(output_dir / "ui_pred_optimized.txt")
    fit = sensor_fit(data_path, ur, ui)
    print(f"Fit to the {fit['n']} sensor readings (largest reading {fit['peak_reading']:.3g}):")
    for name, rmse, worst, (wx, wf) in zip(("u_r", "u_i"), fit["rmse"], fit["max_error"], fit["worst_at"]):
        print(f"  {name}: RMSE {rmse:.3g}, worst {worst:.3g} (x = {wx:g}, f = {wf:g})")


EI_BASE = 1000.0  # FD-PINN_Optimized.py solves for CC in EI = 1000 + CC


def stiffness_history(path: Path) -> np.ndarray:
    """(step, CC) rows from variables.dat, the file DeepXDE's VariableValue callback writes
    during training: one line per logged step, such as "300 [2.513274e+00]"."""
    rows = []
    for line_no, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        step, _, value = line.partition(" ")
        try:
            rows.append((int(float(step)), float(value.strip().strip("[]").split(",")[0])))
        except ValueError:
            raise ValueError(f"{Path(path).name} line {line_no} is not 'step [value]': {line!r}") from None
    if not rows:
        raise ValueError(f"{Path(path).name} has no logged steps")
    return np.array(rows)


def print_stiffness(path: Path, window: int = 5) -> None:
    """The discovered stiffness, and how much CC still moved over the last few logged steps
    (a large change means training stopped before the inverse problem settled)."""
    hist = stiffness_history(path)
    bad = ~np.isfinite(hist[:, 1])
    if bad.any():
        # A diverged run logs "nan" (or "inf") from then on; reporting that as the stiffness
        # hides when it went wrong. Say so, and fall back to the last finite value.
        first_bad = int(hist[np.argmax(bad), 0])
        print(f"CC stopped being finite at step {first_bad}: training diverged.")
        hist = hist[~bad]
        if not len(hist):
            print("  No finite CC was logged, so there is no stiffness to report.")
            return
        print(f"  Last finite value is shown below (step {int(hist[-1, 0])}).")
    step, cc = hist[-1]
    print(f"Discovered stiffness at step {int(step)}: CC = {cc:.6g}, EI = {EI_BASE:g} + CC = {EI_BASE + cc:.6g}")
    if len(hist) > 1:
        earlier = hist[max(0, len(hist) - 1 - window)]
        print(f"  CC changed by {cc - earlier[1]:+.3g} since step {int(earlier[0])}")


def readings_at(data: np.ndarray, freq: float, tol: float = FREQ_TOL) -> np.ndarray:
    """The sensor rows (x, f, u_r, u_i) taken at one frequency."""
    return data[np.abs(data[:, 1] - freq) <= tol]


def visualize_beam_predictions(output_dir: Path = SCRIPT_DIR, data_path: Path = None):
    """Plot the predicted field. When the sensor file is there (data_inverse.txt next to the
    predictions, or data_path), the readings are drawn on it too: where they were taken on the
    position-frequency map, and the measured u_r and u_i against the curves at the peak
    frequency, so the plot shows what the network was actually fitted to."""
    data_path = data_path or output_dir / "data_inverse.txt"
    data = np.loadtxt(data_path, ndmin=2) if data_path.is_file() else None
    if data is not None and data.shape[1] < 4:
        # A short or empty file used to crash the plot (IndexError) before the sensor check below
        # could say what was wrong. Plot the prediction alone.
        print(f"{data_path.name} needs 4 columns (x, f, u_r, u_i), found {data.shape[1]}: "
              "plotting without the sensor readings.")
        data = None
    ur_file = output_dir / "ur_pred_optimized.txt"
    ui_file = output_dir / "ui_pred_optimized.txt"

    if not ur_file.is_file() or not ui_file.is_file():
        print(f"Prediction files {ur_file.name} or {ui_file.name} not found.")
        return None

    ur = load_field(ur_file)
    ui = load_field(ui_file)
    x = np.linspace(0, L, NX)
    f = np.linspace(0, FMAX, NF)

    # Total displacement magnitude: |u| = sqrt(ur^2 + ui^2)
    magnitude = np.sqrt(ur**2 + ui**2)
    peak = int(np.argmax(magnitude.max(axis=1)))  # frequency with the largest response

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), dpi=300)

    # Subplot 1: Real and Imaginary Components at the most excited frequency
    axes[0].plot(x, ur[peak], label="Real Component ($u_r$)", color="#1f77b4", linewidth=2)
    axes[0].plot(x, ui[peak], label="Imaginary Component ($u_i$)", color="#d62728", linewidth=2,
                 linestyle="--")
    axes[0].plot(x, magnitude[peak], label=r"Magnitude $|u|$", color="#2ca02c", linewidth=2)
    if data is not None:
        here = readings_at(data, f[peak])
        if len(here):
            axes[0].scatter(here[:, 0], here[:, 2], color="#1f77b4", edgecolor="k", s=50, zorder=5,
                            label="Measured $u_r$")
            axes[0].scatter(here[:, 0], here[:, 3], color="#d62728", edgecolor="k", s=50, zorder=5,
                            marker="s", label="Measured $u_i$")
    axes[0].set_xlabel("Beam Coordinate ($x$)", fontsize=12)
    axes[0].set_ylabel("Displacement", fontsize=12)
    axes[0].set_title(f"Predicted Complex Beam Deflection at f = {f[peak]:.4f}", fontsize=13,
                      fontweight="bold")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(loc="upper right", frameon=True)

    # Subplot 2: Vibration magnitude over position and frequency
    mesh = axes[1].pcolormesh(x, f, magnitude, shading="auto", cmap="viridis")
    fig.colorbar(mesh, ax=axes[1], label="Displacement Magnitude $|u|$")
    if data is not None:
        axes[1].scatter(data[:, 0], data[:, 1], s=12, color="white", edgecolor="k", linewidth=0.5,
                        label=f"{len(data)} sensor readings")
        axes[1].legend(loc="upper right", frameon=True)
    axes[1].set_xlabel("Beam Coordinate ($x$)", fontsize=12)
    axes[1].set_ylabel("Frequency ($f$)", fontsize=12)
    axes[1].set_title("Beam Vibration Amplitude over Position and Frequency", fontsize=13,
                      fontweight="bold")

    plt.tight_layout()
    output_png = output_dir / "beam_vibration_field.png"
    plt.savefig(output_png)
    plt.close(fig)
    print(f"Successfully generated beam vibration plot: {output_png}")
    return output_png


def main(argv=None) -> int:
    """Command line: plot and report on one training run's outputs."""
    import argparse

    parser = argparse.ArgumentParser(description="Plot and check the FD-PINN beam predictions.")
    parser.add_argument("--dir", type=Path, default=SCRIPT_DIR,
                        help="folder with the run's ur/ui_pred_optimized.txt, loss.dat and variables.dat "
                             "(default: this script's folder); the plot is written there too")
    parser.add_argument("--data", type=Path, default=None,
                        help="sensor readings file (default: data_inverse.txt in --dir, else next to this script)")
    parser.add_argument("--no-plot", action="store_true", help="print the checks only, don't write the PNG")
    args = parser.parse_args(argv)
    if not args.dir.is_dir():
        parser.error(f"--dir {str(args.dir)!r} is not a folder")
    if args.data is not None and not args.data.is_file():
        # Used to be skipped quietly by the plot and then crash the sensor check with a traceback.
        parser.error(f"--data {str(args.data)!r} is not a file")
    data = args.data or next((p for p in (args.dir / "data_inverse.txt", SCRIPT_DIR / "data_inverse.txt")
                              if p.is_file()), None)

    fields = ("ur_pred_optimized.txt", "ui_pred_optimized.txt")
    missing = not all((args.dir / name).is_file() for name in fields)
    have_fields = not missing
    if have_fields:
        # A prediction file from another grid (or cut short) used to end the plot with a
        # traceback, and with --no-plot it showed up only as a skipped sensor check while the
        # run still exited 0. Say what is wrong, skip the plot and the fit, and exit 1.
        try:
            for name in fields:
                load_field(args.dir / name)
        except ValueError as e:
            print(f"Prediction files unusable: {e}")
            have_fields = False
            args.no_plot = True
    if not args.no_plot:
        visualize_beam_predictions(args.dir, data)
    elif missing:
        print("Prediction files ur_pred_optimized.txt or ui_pred_optimized.txt not found.")
    if have_fields and data is not None:
        try:
            print_sensor_fit(data, args.dir)
        except ValueError as e:  # a reading off the beam or off the frequency grid, a short row
            print(f"Sensor check skipped: {e}")
    # Like the sensor check: a loss.dat or variables.dat from another setup (or cut short by a
    # stopped run) is reported and skipped, instead of a traceback after the plot was written.
    if (args.dir / "loss.dat").is_file():
        try:
            print_loss_breakdown(args.dir / "loss.dat")
        except ValueError as e:
            print(f"Loss breakdown skipped: {e}")
    if (args.dir / "variables.dat").is_file():
        try:
            print_stiffness(args.dir / "variables.dat")
        except ValueError as e:
            print(f"Stiffness report skipped: {e}")
    return 0 if have_fields else 1


if __name__ == "__main__":
    raise SystemExit(main())
