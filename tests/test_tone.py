from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from oscillator_cv import tone

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = sorted((ROOT / "tests" / "fixtures" / "predict").glob("*.json"))


@pytest.fixture()
def calibration() -> tone.PotCalibration:
    return tone.PotCalibration.load(tone.DEFAULT_CALIBRATION)


# --------------------------------------------------------------------------- #
# Angle -> resistance
# --------------------------------------------------------------------------- #

def test_calibration_file_is_provisional_and_matches_fit(calibration: tone.PotCalibration) -> None:
    assert calibration.provisional
    assert calibration.method == "linear"
    assert calibration.slope == pytest.approx(36.50)
    assert calibration.intercept == pytest.approx(-2064.0)
    assert calibration.resistance(184.9) == pytest.approx(36.50 * 184.9 - 2064)


def test_resistance_clamps_in_dead_zones(calibration: tone.PotCalibration) -> None:
    assert calibration.resistance(40.0) == 0.0
    assert calibration.resistance(56.0) == 0.0
    assert calibration.resistance(320.0) == 9450.0
    assert calibration.resistance(330.7) == 9450.0
    assert calibration.zone(40.0) == "low dead zone"
    assert calibration.zone(320.0) == "high dead zone"
    assert calibration.zone(180.0) == "travel"
    assert calibration.zone(350.0) == "beyond end stops"


def test_resistance_wraps_past_zero(calibration: tone.PotCalibration) -> None:
    # Just past 0 degrees is closer to the high stop than to the low stop.
    assert calibration.resistance(0.5) == 9450.0
    assert calibration.resistance(359.5) == 9450.0
    assert calibration.resistance(5.0) == 0.0
    assert calibration.resistance(-10.0) == calibration.resistance(350.0)
    assert calibration.resistance(370.0) == calibration.resistance(10.0)


def test_resistance_range_bounds(calibration: tone.PotCalibration) -> None:
    low, high = calibration.resistance_range(180.0, 13.0)
    assert low == pytest.approx(36.50 * 167.0 - 2064, abs=1)
    assert high == pytest.approx(36.50 * 193.0 - 2064, abs=1)
    # Near an end stop the range collapses onto the clamp value.
    assert calibration.resistance_range(40.0, 7.0) == (0.0, 0.0)
    assert calibration.resistance_range(325.0, 7.0) == (9450.0, 9450.0)
    low, high = calibration.resistance_range(60.0, 13.0)
    assert low == 0.0 and high == pytest.approx(36.50 * 73.0 - 2064, abs=1)


def test_resistance_range_across_wrap(calibration: tone.PotCalibration) -> None:
    # 358 +/- 5 stays on the high side of the cut at 0.8 degrees... until it passes it.
    assert calibration.resistance_range(355.0, 4.0) == (9450.0, 9450.0)
    assert calibration.arc_crosses_cut(358.0, 5.0)
    assert calibration.resistance_range(358.0, 5.0) == (0.0, 9450.0)
    assert not calibration.arc_crosses_cut(180.0, 13.0)


def test_interpolate_method() -> None:
    data = json.loads(tone.DEFAULT_CALIBRATION.read_text(encoding="utf-8"))
    data["method"] = "interpolate"
    calibration = tone.PotCalibration.from_dict(data)
    assert calibration.resistance(184.9) == pytest.approx(4750)
    assert calibration.resistance((90.8 + 184.9) / 2) == pytest.approx((1220 + 4750) / 2)
    assert calibration.resistance(20.0) == pytest.approx(1)
    assert calibration.resistance(340.0) == pytest.approx(9450)


# --------------------------------------------------------------------------- #
# Table interpolation
# --------------------------------------------------------------------------- #

def _write_table(path: Path, rows: list[tuple[float, int, int, float]], metadata: dict | None = None) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Rp", "s_left", "s_right", "freq_hz"])
        writer.writerows(rows)
    if metadata is not None:
        metadata = {**metadata, "csv_sha256": hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()}
        path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    return path


@pytest.fixture()
def synthetic_table(tmp_path: Path) -> tone.FrequencyTable:
    rows = []
    for (left, right), scale in {(0, 0): 1.0, (1, 0): 0.70, (0, 1): 0.66, (1, 1): 0.5}.items():
        for rp, base in [(1.0, 600.0), (5000.0, 400.0), (9450.0, 300.0)]:
            rows.append((rp, left, right, base * scale))
    path = _write_table(tmp_path / "table.csv", rows, {"simulator": "synthetic", "provisional": True})
    return tone.FrequencyTable.load(path)


def test_table_interpolation(synthetic_table: tone.FrequencyTable) -> None:
    assert synthetic_table.frequency((0, 0), 1.0) == pytest.approx(600.0)
    assert synthetic_table.frequency((0, 0), 2500.5) == pytest.approx(500.0)
    assert synthetic_table.frequency((1, 1), 5000.0) == pytest.approx(200.0)
    # Outside the table span the nearest value is used.
    assert synthetic_table.frequency((0, 0), 0.0) == pytest.approx(600.0)
    assert synthetic_table.frequency((0, 0), 20000.0) == pytest.approx(300.0)
    assert synthetic_table.simulator == "synthetic"
    assert synthetic_table.provisional


def test_table_range_includes_interior_points(tmp_path: Path) -> None:
    # A non-monotonic curve: the interior table point is the maximum.
    path = _write_table(tmp_path / "bump.csv", [(0, 0, 0, 100.0), (50, 0, 0, 180.0), (100, 0, 0, 120.0)])
    table = tone.FrequencyTable.load(path)
    assert table.frequency_range((0, 0), 10.0, 90.0) == (pytest.approx(116.0), pytest.approx(180.0))


def test_table_requires_columns(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("Rp,freq\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        tone.FrequencyTable.load(path)


def test_replaced_csv_cannot_use_stale_metadata(tmp_path: Path) -> None:
    path = _write_table(tmp_path / "table.csv", [(1, 0, 0, 600)], {"simulator": "ltspice", "provisional": False})
    assert not tone.FrequencyTable.load(path).provisional
    _write_table(path, [(1, 0, 0, 500)])
    with pytest.raises(ValueError, match="table and metadata do not match"):
        tone.FrequencyTable.load(path)
    path.with_suffix(".json").write_text('{"simulator":"ltspice","provisional":false}', encoding="utf-8")
    assert tone.FrequencyTable.load(path).provisional


def test_predict_ranges_and_mapping(calibration: tone.PotCalibration, synthetic_table: tone.FrequencyTable) -> None:
    model = tone.ToneModel()
    result = json.loads(FIXTURES[0].read_text(encoding="utf-8"))
    result["potentiometer"]["angle_deg"] = 184.9
    result["switches"]["left"]["on"] = True
    result["switches"]["right"]["on"] = False
    prediction = tone.predict_tone(result, calibration, synthetic_table, model)
    f = prediction["frequency_hz"]
    assert prediction["resistance_ohm"]["nominal"] == pytest.approx(36.50 * 184.9 - 2064)
    # Unverified mapping: one-ON results cover both table rows.
    assert len(prediction["table_rows_used"]) == 2
    assert f["angle_bound"][0] <= f["angle_typical"][0] <= f["nominal"] <= f["angle_typical"][1] <= f["angle_bound"][1]
    assert f["combined"][0] == pytest.approx(f["angle_bound"][0] / 1.1)
    assert f["combined"][1] == pytest.approx(f["angle_bound"][1] / 0.9)
    # Verified mapping uses only the assigned row; swapping the mapping swaps the row.
    verified = tone.ToneModel(mapping_verified=True)
    assert len(tone.predict_tone(result, calibration, synthetic_table, verified)["table_rows_used"]) == 1
    swapped = tone.ToneModel(left_cap="Cadd2", right_cap="Cadd1", mapping_verified=True)
    rows = tone.predict_tone(result, calibration, synthetic_table, swapped)["table_rows_used"]
    assert rows == [{"Cadd1_on": False, "Cadd2_on": True}]


def test_correction_factor_scales_everything(calibration, synthetic_table) -> None:
    result = json.loads(FIXTURES[0].read_text(encoding="utf-8"))
    base = tone.predict_tone(result, calibration, synthetic_table, tone.ToneModel())
    scaled = tone.predict_tone(result, calibration, synthetic_table, tone.ToneModel(correction_factor=1.25))
    assert scaled["frequency_hz"]["nominal"] == pytest.approx(1.25 * base["frequency_hz"]["nominal"])
    assert scaled["frequency_hz"]["combined"][1] == pytest.approx(1.25 * base["frequency_hz"]["combined"][1])


def test_null_angle_is_an_error(calibration, synthetic_table) -> None:
    result = json.loads(FIXTURES[0].read_text(encoding="utf-8"))
    result["potentiometer"]["angle_deg"] = None
    with pytest.raises(ValueError):
        tone.predict_tone(result, calibration, synthetic_table, tone.ToneModel())


@pytest.mark.parametrize("angle", ["NaN", float("nan"), float("inf"), True])
def test_invalid_angle_is_an_error(calibration, synthetic_table, angle) -> None:
    result = json.loads(FIXTURES[0].read_text(encoding="utf-8"))
    result["potentiometer"]["angle_deg"] = angle
    with pytest.raises(ValueError, match="finite JSON number"):
        tone.predict_tone(result, calibration, synthetic_table, tone.ToneModel())


def test_string_false_cannot_enable_switch(calibration, synthetic_table) -> None:
    result = json.loads(FIXTURES[0].read_text(encoding="utf-8"))
    result["switches"]["left"]["on"] = "false"
    with pytest.raises(ValueError, match="switches.left.on must be a JSON boolean"):
        tone.predict_tone(result, calibration, synthetic_table, tone.ToneModel())


# --------------------------------------------------------------------------- #
# Committed data and CLI
# --------------------------------------------------------------------------- #

def test_committed_table_covers_all_combinations() -> None:
    model = tone.ToneModel.load(tone.DEFAULT_MODEL)
    table = tone.FrequencyTable.load(tone.find_default_table(model))
    assert set(table.curves) == {(0, 0), (1, 0), (0, 1), (1, 1)}
    for rps, freqs in table.curves.values():
        assert rps[0] <= 1.0 and rps[-1] == pytest.approx(9450.0)
        assert all(a > b for a, b in zip(freqs, freqs[1:])), "frequency should fall as Rp rises"
    assert table.metadata["simulator"] in {"ltspice", "ngspice"}
    if table.metadata["simulator"] != "ltspice":
        assert table.provisional


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda p: p.stem)
def test_cli_runs_on_fixtures(fixture: Path, tmp_path: Path) -> None:
    out = tmp_path / "tone.json"
    completed = subprocess.run(
        [sys.executable, "-m", "oscillator_cv.tone", str(fixture), "--json", str(out)],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    assert "Hz" in completed.stdout and "Assumptions:" in completed.stdout
    prediction = json.loads(out.read_text(encoding="utf-8"))
    f = prediction["frequency_hz"]
    assert f["combined"][0] < f["nominal"] < f["combined"][1]
    assert prediction["input"]["image"] == json.loads(fixture.read_text(encoding="utf-8"))["image"]


def test_cli_subcommand_json_stdout() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "oscillator_cv", "predict-tone", str(FIXTURES[0]), "--json", "-"],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    prediction = json.loads(completed.stdout)
    assert prediction["summary"].startswith("left ")


@pytest.fixture()
def sweep_module():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import sweep_frequency as sweep
    finally:
        sys.path.pop(0)
    return sweep


def test_failed_sweep_checks_preserve_existing_table(sweep_module, tmp_path, monkeypatch) -> None:
    class Backend:
        name = "ltspice"

        def __init__(self, work_dir, exe):
            pass

        def version(self):
            return "test"

        def period(self, asc_text, run_name):
            return 0.025

    def fail_checks(*_):
        raise RuntimeError("tolerance checks failed")

    monkeypatch.setattr(sweep_module, "LtspiceBackend", Backend)
    monkeypatch.setattr(sweep_module, "run_checks", fail_checks)
    path = _write_table(tmp_path / "table.csv", [(1, 0, 0, 600)], {"simulator": "ngspice"})
    with pytest.raises(RuntimeError, match="tolerance checks failed"):
        sweep_module.main(["--simulator", "ltspice", "--steps", "2", "--output", str(path), "--checks"])
    table = tone.FrequencyTable.load(path)
    assert table.simulator == "ngspice"
    assert table.frequency((0, 0), 1) == 600


def test_sweep_script_netlist_and_parsing(sweep_module) -> None:
    sweep = sweep_module
    base = sweep.read_asc(sweep.DEFAULT_SCHEMATIC)
    variant = sweep.build_variant(base, "ngspice", 4725.0, 1, 0)
    assert "PULSE" not in variant and "VBTN BTN 0 0" in variant
    netlist = sweep.asc_to_netlist(variant)
    lines = {line.split()[0]: line.split()[1:] for line in netlist.splitlines() if line and line[0] in "RCQVSD"}
    assert "T" in lines["R6"][:2]
    assert set(lines["C4"][:2]) == {"O1", "B2"} and set(lines["C1"][:2]) == {"O1", "B2"}
    assert set(lines["C5"][:2]) == {"O2", "B1"} and set(lines["C2"][:2]) == {"O2", "B1"}
    assert "Cadd1=1e-07" in netlist and "Cadd2=1e-12" in netlist
    assert sweep.parse_tsweep("tsweep              =  2.497215e-02 targ=  7.6e-02 trig=  5.1e-02") == pytest.approx(0.02497215)
    assert sweep.parse_tsweep("tsweep=0.0256786828812 FROM 5.0012 TO 5.0377") == pytest.approx(0.0256786828812)
    assert sweep.rp_grid(50)[0] == 1.0 and sweep.rp_grid(50)[-1] == 9450.0 and len(sweep.rp_grid(50)) == 50
