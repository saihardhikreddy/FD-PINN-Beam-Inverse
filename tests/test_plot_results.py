import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import plot_results  # noqa: E402


def test_bundled_predictions_reshape_to_frequency_by_position():
    field = plot_results.load_field(plot_results.SCRIPT_DIR / "ur_pred_optimized.txt")
    assert field.shape == (plot_results.NF, plot_results.NX)


def test_reshape_keeps_rows_as_frequencies(tmp_path):
    # Same layout as FD-PINN_Optimized.py: meshgrid(x, f) flattened row by row.
    x = np.linspace(0, plot_results.L, plot_results.NX)
    f = np.linspace(0, plot_results.FMAX, plot_results.NF)
    X, F = np.meshgrid(x, f)
    np.savetxt(tmp_path / "f.txt", F.flatten())
    field = plot_results.load_field(tmp_path / "f.txt")
    assert np.allclose(field[:, 0], f) and np.allclose(field[7], f[7])


def test_wrong_size_is_rejected(tmp_path):
    np.savetxt(tmp_path / "bad.txt", np.zeros(10))
    with pytest.raises(ValueError, match="expected 41 x 101"):
        plot_results.load_field(tmp_path / "bad.txt")


def test_plot_is_written(tmp_path):
    rng = np.random.default_rng(0)
    for name in ("ur_pred_optimized.txt", "ui_pred_optimized.txt"):
        np.savetxt(tmp_path / name, rng.normal(size=plot_results.NF * plot_results.NX))
    assert plot_results.visualize_beam_predictions(tmp_path).is_file()


def test_missing_files_return_none(tmp_path):
    assert plot_results.visualize_beam_predictions(tmp_path) is None


def test_loss_breakdown_matches_the_reported_final_loss():
    info = plot_results.loss_breakdown(plot_results.SCRIPT_DIR / "loss.dat")
    assert info["steps"] == (0, 3000)
    # The README quotes a final combined loss of 1.58e+02.
    assert info["total"][1] == pytest.approx(158, abs=1)
    assert info["total"][1] < info["total"][0]
    assert list(info["terms"]) == plot_results.LOSS_TERMS


def test_loss_breakdown_rejects_a_short_file(tmp_path):
    np.savetxt(tmp_path / "loss.dat", [[0, 1.0, 2.0]])
    with pytest.raises(ValueError, match="expected at least 8"):
        plot_results.loss_breakdown(tmp_path / "loss.dat")


def test_grid_matches_the_training_script():
    """plot_results.py reshapes the predictions with its own copy of the grid. If the training
    script's grid changes and this copy doesn't, every plot is silently scrambled. The training
    script needs DeepXDE to import, so read its constants from the source instead."""
    import ast

    tree = ast.parse((Path(plot_results.__file__).parent / "FD-PINN_Optimized.py").read_text(encoding="utf-8"))
    consts = {t.id: node.value.value for node in tree.body if isinstance(node, ast.Assign)
              for t in node.targets if isinstance(t, ast.Name) and isinstance(node.value, ast.Constant)}
    grids = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and getattr(node.value.func, "attr", "") == "linspace"):
            _, stop, num = node.value.args
            grids[node.targets[0].id] = (consts[stop.id], num.value)
    assert grids["x_star"] == (plot_results.L, plot_results.NX)
    assert grids["f_star"] == (plot_results.FMAX, plot_results.NF)


def test_sensor_fit_of_the_bundled_results():
    d = plot_results.SCRIPT_DIR
    fit = plot_results.sensor_fit(d / "data_inverse.txt", plot_results.load_field(d / "ur_pred_optimized.txt"),
                                  plot_results.load_field(d / "ui_pred_optimized.txt"))
    assert fit["n"] == 41
    assert fit["rmse"] == pytest.approx((0.361, 0.789), abs=1e-3)
    assert fit["peak_reading"] == pytest.approx(5.21)


def test_sensor_fit_is_zero_for_a_perfect_field(tmp_path):
    x = np.linspace(0, plot_results.L, plot_results.NX)
    f = np.linspace(0, plot_results.FMAX, plot_results.NF)
    X, F = np.meshgrid(x, f)
    ur, ui = np.sin(X) * F, np.cos(X) + F
    # Readings on the grid (x = 5 is position 50), so the field reproduces them exactly.
    pos = np.full(5, 5.0)
    freqs = f[[0, 3, 10, 20, 40]]
    rows = [[p_, q, np.sin(p_) * q, np.cos(p_) + q] for p_, q in zip(pos, freqs)]
    np.savetxt(tmp_path / "data.txt", rows)
    fit = plot_results.sensor_fit(tmp_path / "data.txt", ur, ui)
    assert fit["rmse"] == pytest.approx((0, 0), abs=1e-12)


def test_sensor_fit_says_where_the_worst_error_is(tmp_path):
    x = np.linspace(0, plot_results.L, plot_results.NX)
    f = np.linspace(0, plot_results.FMAX, plot_results.NF)
    X, F = np.meshgrid(x, f)
    ur, ui = np.sin(X) * F, np.cos(X) + F
    rows = [[p_, f[k], np.sin(p_) * f[k], np.cos(p_) + f[k]] for p_, k in ((2.0, 4), (5.0, 10), (7.0, 20))]
    rows[1][2] += 0.3    # one bad u_r reading at x = 5
    rows[2][3] -= 0.1    # one bad u_i reading at x = 7
    np.savetxt(tmp_path / "data.txt", rows)
    fit = plot_results.sensor_fit(tmp_path / "data.txt", ur, ui)
    assert fit["worst_at"][0] == pytest.approx((5.0, f[10]))
    assert fit["worst_at"][1] == pytest.approx((7.0, f[20]))
    assert fit["max_error"] == pytest.approx((0.3, 0.1), abs=1e-9)


def test_sensor_fit_rejects_off_grid_frequencies(tmp_path):
    np.savetxt(tmp_path / "data.txt", [[5.0, 0.013, 1.0, 1.0]])
    field = np.zeros((plot_results.NF, plot_results.NX))
    with pytest.raises(ValueError, match="away from the prediction grid"):
        plot_results.sensor_fit(tmp_path / "data.txt", field, field)


def test_sensor_fit_accepts_frequencies_saved_in_single_precision(tmp_path):
    f = np.linspace(0, plot_results.FMAX, plot_results.NF)
    rows = np.array([[5.0, fk, 0.0, 0.0] for fk in f], dtype=np.float32).astype(np.float64)
    assert np.abs(rows[:, 1] - f).max() > 1e-9   # float32 rounding, as an exported file has
    np.savetxt(tmp_path / "data.txt", rows, fmt="%.10g")
    field = np.zeros((plot_results.NF, plot_results.NX))
    assert plot_results.sensor_fit(tmp_path / "data.txt", field, field)["n"] == plot_results.NF
    assert len(plot_results.readings_at(rows, f[27])) == 1


def test_sensor_fit_rejects_positions_off_the_beam(tmp_path):
    field = np.zeros((plot_results.NF, plot_results.NX))
    for x in (-0.5, plot_results.L + 2):
        np.savetxt(tmp_path / "data.txt", [[5.0, 0.0, 1.0, 1.0], [x, 0.0, 1.0, 1.0]])
        with pytest.raises(ValueError, match="off the 10-long beam"):
            plot_results.sensor_fit(tmp_path / "data.txt", field, field)
    np.savetxt(tmp_path / "data.txt", [[0.0, 0.0, 0.0, 0.0], [plot_results.L, 0.0, 0.0, 0.0]])  # the supports
    assert plot_results.sensor_fit(tmp_path / "data.txt", field, field)["n"] == 2


@pytest.mark.parametrize("text", ["", "# x f u_r u_i\n"])
def test_sensor_fit_says_an_empty_file_has_no_readings(tmp_path, text):
    (tmp_path / "data.txt").write_text(text)
    field = np.zeros((plot_results.NF, plot_results.NX))
    with pytest.raises(ValueError, match="data.txt has no sensor readings"):
        plot_results.sensor_fit(tmp_path / "data.txt", field, field)


def test_sensor_fit_refuses_a_one_column_file(tmp_path):
    # Four numbers one per line used to be taken as a single reading (x, f, u_r, u_i).
    (tmp_path / "data.txt").write_text("5\n0.25\n0\n0\n")
    field = np.zeros((plot_results.NF, plot_results.NX))
    with pytest.raises(ValueError, match="needs 4 columns .* found 1"):
        plot_results.sensor_fit(tmp_path / "data.txt", field, field)


def test_readings_at_one_frequency():
    data = np.array([[5, 0.0, 1, 2], [5, 0.0125, 3, 4], [7, 0.0125, 5, 6]])
    assert plot_results.readings_at(data, 0.0125)[:, 0].tolist() == [5, 7]
    assert len(plot_results.readings_at(data, 0.3)) == 0


def test_plot_with_sensor_readings(tmp_path):
    import shutil
    for name in ("ur_pred_optimized.txt", "ui_pred_optimized.txt", "data_inverse.txt"):
        shutil.copy(plot_results.SCRIPT_DIR / name, tmp_path / name)
    png = plot_results.visualize_beam_predictions(tmp_path)
    assert png.is_file() and png.stat().st_size > 10_000


@pytest.mark.parametrize("readings", ["5 0.0125 4.75\n7 0.0125 3.1\n", "5 0.0125 4.75\n", ""])
def test_short_sensor_file_still_plots_the_prediction(tmp_path, capsys, readings):
    import shutil
    for name in ("ur_pred_optimized.txt", "ui_pred_optimized.txt"):
        shutil.copy(plot_results.SCRIPT_DIR / name, tmp_path / name)
    (tmp_path / "data_inverse.txt").write_text(readings)   # u_i column missing, or nothing at all
    png = plot_results.visualize_beam_predictions(tmp_path)
    assert png.is_file()
    assert "needs 4 columns" in capsys.readouterr().out


def test_stiffness_history_reads_deepxde_variable_logs(tmp_path, capsys):
    from plot_results import print_stiffness, stiffness_history

    log = tmp_path / "variables.dat"
    log.write_text("0 [1.000000e+00]\n100 [2.500000e+00]\n\n200 [2.750000e+00]\n")
    hist = stiffness_history(log)
    assert hist.tolist() == [[0, 1.0], [100, 2.5], [200, 2.75]]
    print_stiffness(log, window=1)
    out = capsys.readouterr().out
    assert "step 200: CC = 2.75, EI = 1000 + CC = 1002.75" in out
    assert "changed by +0.25 since step 100" in out


def test_print_stiffness_flags_a_diverged_run(tmp_path, capsys):
    from plot_results import print_stiffness

    log = tmp_path / "variables.dat"
    log.write_text("0 [1.000000e+00]\n100 [2.500000e+00]\n200 [nan]\n300 [nan]\n")
    print_stiffness(log, window=1)
    out = capsys.readouterr().out
    assert "stopped being finite at step 200" in out
    assert "step 100: CC = 2.5" in out
    assert "CC = nan" not in out

    log.write_text("0 [nan]\n100 [inf]\n")
    print_stiffness(log)
    out = capsys.readouterr().out
    assert "step 0" in out and "No finite CC" in out


def test_stiffness_history_rejects_other_files(tmp_path):
    from plot_results import stiffness_history

    bad = tmp_path / "variables.dat"
    for text in ("", "step value\n", "100 [abc]\n"):
        bad.write_text(text)
        with pytest.raises(ValueError):
            stiffness_history(bad)


def test_command_line_on_another_run_folder(tmp_path, capsys):
    import shutil

    here = Path(plot_results.__file__).resolve().parent
    for name in ("ur_pred_optimized.txt", "ui_pred_optimized.txt", "loss.dat"):
        shutil.copy(here / name, tmp_path / name)
    (tmp_path / "variables.dat").write_text("0 [1.000000e+00]\n100 [1.500000e+00]\n")
    assert plot_results.main(["--dir", str(tmp_path), "--no-plot"]) == 0
    out = capsys.readouterr().out
    assert "Fit to the 41 sensor readings" in out  # data_inverse.txt found next to the script
    assert "Training loss by term" in out and "EI = 1000 + CC = 1001.5" in out
    assert not (tmp_path / "beam_vibration_field.png").exists()

    assert plot_results.main(["--dir", str(tmp_path)]) == 0
    assert (tmp_path / "beam_vibration_field.png").is_file()


def test_command_line_reports_a_folder_without_predictions(tmp_path, capsys):
    assert plot_results.main(["--dir", str(tmp_path), "--no-plot"]) == 1
    assert "not found" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        plot_results.main(["--dir", str(tmp_path / "missing")])


def test_command_line_explains_a_bad_sensor_file(tmp_path, capsys):
    import shutil

    here = Path(plot_results.__file__).resolve().parent
    for name in ("ur_pred_optimized.txt", "ui_pred_optimized.txt"):
        shutil.copy(here / name, tmp_path / name)
    with pytest.raises(SystemExit):  # a mistyped --data path is an argument error, not a traceback
        plot_results.main(["--dir", str(tmp_path), "--no-plot", "--data", str(tmp_path / "nope.txt")])
    bad = tmp_path / "readings.txt"
    bad.write_text("12.0 0.25 0.1 0.2\n")  # off the 10 m beam
    assert plot_results.main(["--dir", str(tmp_path), "--no-plot", "--data", str(bad)]) == 0
    assert "Sensor check skipped: a sensor position (12) is off the 10-long beam" in capsys.readouterr().out


def test_command_line_skips_a_bad_loss_or_variables_file(tmp_path, capsys):
    import shutil

    here = Path(plot_results.__file__).resolve().parent
    for name in ("ur_pred_optimized.txt", "ui_pred_optimized.txt"):
        shutil.copy(here / name, tmp_path / name)
    for loss_text, var_text in (("", ""), ("0 1.0 2.0\n", "step value\n"), ("x y z\n", "100 [abc]\n")):
        (tmp_path / "loss.dat").write_text(loss_text)
        (tmp_path / "variables.dat").write_text(var_text)
        assert plot_results.main(["--dir", str(tmp_path), "--no-plot"]) == 0
        out = capsys.readouterr().out
        assert "Fit to the 41 sensor readings" in out  # the other checks still ran
        assert "Loss breakdown skipped:" in out and "Stiffness report skipped:" in out


def test_loss_breakdown_names_an_empty_file(tmp_path):
    empty = tmp_path / "loss.dat"
    empty.write_text("")
    with pytest.raises(ValueError, match="no logged steps"):
        plot_results.loss_breakdown(empty)


def test_command_line_reports_a_prediction_file_of_the_wrong_size(tmp_path, capsys):
    import shutil

    here = Path(plot_results.__file__).resolve().parent
    shutil.copy(here / "ur_pred_optimized.txt", tmp_path / "ur_pred_optimized.txt")
    (tmp_path / "ui_pred_optimized.txt").write_text("0.1\n0.2\n0.3\n")  # a run cut short
    for extra in ([], ["--no-plot"]):
        assert plot_results.main(["--dir", str(tmp_path), *extra]) == 1
        out = capsys.readouterr().out
        assert "Prediction files unusable: ui_pred_optimized.txt has 3 values" in out
        assert "Sensor check skipped" not in out
    assert not (tmp_path / "beam_vibration_field.png").exists()


def test_nan_predictions_are_rejected(tmp_path, capsys):
    import shutil

    values = np.ones(plot_results.NF * plot_results.NX)
    values[[3, 50]] = [np.nan, np.inf]
    np.savetxt(tmp_path / "ui_pred_optimized.txt", values)
    with pytest.raises(ValueError, match="2 NaN or infinite values"):
        plot_results.load_field(tmp_path / "ui_pred_optimized.txt")
    shutil.copy(plot_results.SCRIPT_DIR / "ur_pred_optimized.txt", tmp_path / "ur_pred_optimized.txt")
    assert plot_results.main(["--dir", str(tmp_path), "--no-plot"]) == 1
    assert "did training diverge?" in capsys.readouterr().out


def test_sensor_fit_rejects_nan_readings(tmp_path):
    field = np.zeros((plot_results.NF, plot_results.NX))
    for bad in ([np.nan, 0.0, 1.0, 1.0], [5.0, np.nan, 1.0, 1.0], [5.0, 0.0, np.inf, 1.0]):
        np.savetxt(tmp_path / "data.txt", [[5.0, 0.0, 1.0, 1.0], bad])
        with pytest.raises(ValueError, match="sensor reading 2 has a NaN or infinite value"):
            plot_results.sensor_fit(tmp_path / "data.txt", field, field)


def test_loss_breakdown_reports_where_training_diverged(tmp_path, capsys):
    rows = np.ones((3, 17))
    rows[:, 0] = [0, 1000, 2000]
    rows[1, 3] = np.nan            # sensor data (real) blows up at step 1000
    rows[2, 1:9] = np.inf
    np.savetxt(tmp_path / "loss.dat", rows)
    info = plot_results.loss_breakdown(tmp_path / "loss.dat")
    assert info["diverged"] == (1000, ["sensor data (real)"])
    plot_results.print_loss_breakdown(tmp_path / "loss.dat")
    assert "sensor data (real) became NaN or infinite at step 1000" in capsys.readouterr().out
    assert plot_results.loss_breakdown(plot_results.SCRIPT_DIR / "loss.dat")["diverged"] is None
