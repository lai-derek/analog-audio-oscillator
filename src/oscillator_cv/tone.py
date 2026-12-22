"""Predict the oscillator's tone from one CNN ``predict`` result.

Chain::

    predict JSON -> switch states + dial angle
                 -> potentiometer resistance range (Rp)
                 -> added capacitors (Cadd1, Cadd2)
                 -> frequency range from a pre-computed circuit sweep table

Inputs that can be replaced without touching code:

- ``data/calibration/potentiometer/angle-calibration.json``: angle -> Rp.
- ``data/tone/tone-model.json``: angle uncertainty, capacitor tolerance,
  switch mapping, frequency correction factor, and table search order.
- ``data/tone/frequency-table-*.csv`` (``Rp,s_left,s_right,freq_hz``) with an
  optional sidecar ``.json`` written by ``scripts/sweep_frequency.py``.

This module uses only the standard library, so it does not load the CNN.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import io
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CHECKOUT_DATA = Path(__file__).resolve().parents[2] / "data"
DATA_DIR = (CHECKOUT_DATA if (CHECKOUT_DATA / "tone" / "tone-model.json").is_file()
            else Path(__file__).resolve().parent / "_tone_data")
DEFAULT_CALIBRATION = DATA_DIR / "calibration" / "potentiometer" / "angle-calibration.json"
DEFAULT_MODEL = DATA_DIR / "tone" / "tone-model.json"
DEFAULT_TABLE_DIR = DATA_DIR / "tone"

ARC_STEP_DEG = 0.05
TABLE_SPAN_SLACK_OHM = 5.0


# --------------------------------------------------------------------------- #
# Angle -> resistance
# --------------------------------------------------------------------------- #

@dataclass
class PotCalibration:
    method: str
    slope: float | None
    intercept: float | None
    points: list[tuple[float, float]]
    r_min: float
    r_max: float
    wrap_cut_deg: float
    end_stops_deg: tuple[float, float]
    electrical_travel_deg: tuple[float, float]
    convention_offset_deg: float
    provisional: bool
    source: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any], source: str = "") -> "PotCalibration":
        method = data.get("method", "linear")
        if method not in {"linear", "interpolate"}:
            raise ValueError(f"unknown calibration method: {method}")
        points = sorted((float(p["angle_deg"]), float(p["resistance_ohm"])) for p in data.get("points", []))
        fit = data.get("linear_fit", {})
        clamp = data.get("clamp_ohm", [0.0, 9450.0])
        stops = data.get("end_stops_deg", {})
        travel = data.get("electrical_travel_deg", [0.0, 360.0])
        calibration = cls(
            method=method,
            slope=float(fit["slope_ohm_per_deg"]) if "slope_ohm_per_deg" in fit else None,
            intercept=float(fit["intercept_ohm"]) if "intercept_ohm" in fit else None,
            points=points,
            r_min=float(clamp[0]),
            r_max=float(clamp[1]),
            wrap_cut_deg=float(data.get("wrap_cut_deg", 0.0)) % 360.0,
            end_stops_deg=(float(stops.get("low", 0.0)), float(stops.get("high", 360.0))),
            electrical_travel_deg=(float(travel[0]), float(travel[1])),
            convention_offset_deg=float(data.get("convention_offset_deg", 0.0)),
            provisional=bool(data.get("provisional", True)),
            source=source,
        )
        if method == "linear" and (calibration.slope is None or calibration.intercept is None):
            raise ValueError("linear calibration needs linear_fit.slope_ohm_per_deg and intercept_ohm")
        if method == "interpolate" and len(points) < 2:
            raise ValueError("interpolate calibration needs at least two points")
        return calibration

    @classmethod
    def load(cls, path: Path) -> "PotCalibration":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")), source=str(path))

    def unwrap(self, angle_deg: float) -> float:
        """Map any angle into ``[wrap_cut, wrap_cut + 360)``.

        The cut sits in the unreachable gap between the end stops, so an angle a
        little past 0 degrees is treated as being near the high stop.
        """
        return self.wrap_cut_deg + (angle_deg - self.wrap_cut_deg) % 360.0

    def resistance(self, angle_deg: float) -> float:
        theta = self.unwrap(angle_deg)
        if self.method == "linear":
            value = self.slope * theta + self.intercept
        else:
            value = _interp(theta, [p[0] for p in self.points], [p[1] for p in self.points])
        return min(max(value, self.r_min), self.r_max)

    def resistance_range(self, angle_deg: float, half_width_deg: float) -> tuple[float, float]:
        """Lowest and highest Rp over the arc ``angle +/- half_width`` (wraps past 0/360)."""
        if half_width_deg <= 0:
            value = self.resistance(angle_deg)
            return value, value
        steps = max(2, int(math.ceil(2 * half_width_deg / ARC_STEP_DEG)))
        values = [self.resistance(angle_deg - half_width_deg + 2 * half_width_deg * i / steps)
                  for i in range(steps + 1)]
        return min(values), max(values)

    def arc_crosses_cut(self, angle_deg: float, half_width_deg: float) -> bool:
        theta = self.unwrap(angle_deg)
        return theta - half_width_deg < self.wrap_cut_deg or theta + half_width_deg >= self.wrap_cut_deg + 360.0

    def zone(self, angle_deg: float) -> str:
        """``travel``, ``low dead zone``, ``high dead zone``, or ``beyond end stops``."""
        theta = self.unwrap(angle_deg)
        low_stop, high_stop = self.end_stops_deg
        start, end = self.electrical_travel_deg
        if theta < low_stop or theta > high_stop:
            return "beyond end stops"
        if theta < start:
            return "low dead zone"
        if theta > end:
            return "high dead zone"
        return "travel"


def _interp(x: float, xs: list[float], ys: list[float]) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    index = bisect.bisect_right(xs, x)
    x0, x1 = xs[index - 1], xs[index]
    y0, y1 = ys[index - 1], ys[index]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


# --------------------------------------------------------------------------- #
# Resistance -> frequency
# --------------------------------------------------------------------------- #

@dataclass
class FrequencyTable:
    curves: dict[tuple[int, int], tuple[list[float], list[float]]]
    metadata: dict[str, Any] = field(default_factory=dict)
    source: str = ""

    @classmethod
    def load(cls, path: Path) -> "FrequencyTable":
        path = Path(path)
        rows: dict[tuple[int, int], list[tuple[float, float]]] = {}
        csv_text = path.read_text(encoding="utf-8")
        with io.StringIO(csv_text) as handle:
            reader = csv.DictReader(handle)
            required = {"Rp", "s_left", "s_right", "freq_hz"}
            if not reader.fieldnames or not required <= {name.strip() for name in reader.fieldnames}:
                raise ValueError(f"{path} must have columns Rp,s_left,s_right,freq_hz")
            for row in reader:
                row = {key.strip(): value for key, value in row.items()}
                combo = (int(float(row["s_left"])), int(float(row["s_right"])))
                rows.setdefault(combo, []).append((float(row["Rp"]), float(row["freq_hz"])))
        curves = {}
        for combo, values in rows.items():
            values.sort()
            curves[combo] = ([v[0] for v in values], [v[1] for v in values])
        metadata = {}
        sidecar = path.with_suffix(".json")
        if sidecar.exists():
            candidate = json.loads(sidecar.read_text(encoding="utf-8"))
            digest = candidate.get("csv_sha256")
            if digest is not None:
                if digest != hashlib.sha256(csv_text.encode("utf-8")).hexdigest():
                    raise ValueError(f"frequency table and metadata do not match: {path} and {sidecar}")
                metadata = candidate
        return cls(curves=curves, metadata=metadata, source=str(path))

    def _curve(self, combo: tuple[int, int]) -> tuple[list[float], list[float]]:
        if combo not in self.curves:
            raise ValueError(f"table {self.source or ''} has no rows for switch combination {combo}")
        return self.curves[combo]

    def frequency(self, combo: tuple[int, int], rp: float) -> float:
        rps, freqs = self._curve(combo)
        return _interp(rp, rps, freqs)

    def frequency_range(self, combo: tuple[int, int], rp_low: float, rp_high: float) -> tuple[float, float]:
        """Min and max frequency for Rp anywhere in ``[rp_low, rp_high]``."""
        rps, freqs = self._curve(combo)
        values = [self.frequency(combo, rp_low), self.frequency(combo, rp_high)]
        values += [f for r, f in zip(rps, freqs) if rp_low < r < rp_high]
        return min(values), max(values)

    def rp_span(self, combo: tuple[int, int]) -> tuple[float, float]:
        rps, _ = self._curve(combo)
        return rps[0], rps[-1]

    @property
    def simulator(self) -> str:
        return str(self.metadata.get("simulator", "unknown"))

    @property
    def provisional(self) -> bool:
        return bool(self.metadata.get("provisional", True))


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #

@dataclass
class ToneModel:
    bound_deg: float = 10.0
    typical_deg: float = 4.0
    add_convention_offset: bool = True
    capacitor_tolerance: float = 0.10
    correction_factor: float = 1.0
    left_cap: str = "Cadd1"
    right_cap: str = "Cadd2"
    mapping_verified: bool = False
    tables: list[str] = field(default_factory=lambda: ["frequency-table-ltspice.csv"])

    @classmethod
    def load(cls, path: Path) -> "ToneModel":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        angle = data.get("angle_uncertainty_deg", {})
        mapping = data.get("switch_mapping", {})
        model = cls(
            bound_deg=float(angle.get("bound", 10.0)),
            typical_deg=float(angle.get("typical", 4.0)),
            add_convention_offset=bool(angle.get("add_calibration_convention_offset", True)),
            capacitor_tolerance=float(data.get("capacitor_tolerance", 0.10)),
            correction_factor=float(data.get("frequency_correction_factor", 1.0)),
            left_cap=mapping.get("left", "Cadd1"),
            right_cap=mapping.get("right", "Cadd2"),
            mapping_verified=bool(mapping.get("verified", False)),
            tables=list(data.get("tables", cls().tables)),
        )
        if {model.left_cap, model.right_cap} != {"Cadd1", "Cadd2"}:
            raise ValueError("switch_mapping must assign Cadd1 and Cadd2 to the two switches")
        if not 0 <= model.capacitor_tolerance < 1:
            raise ValueError("capacitor_tolerance must be in [0, 1)")
        if not model.correction_factor > 0:
            raise ValueError("frequency_correction_factor must be positive")
        return model

    def table_key(self, left_on: bool, right_on: bool) -> tuple[int, int]:
        """Table rows are keyed (Cadd1 ON, Cadd2 ON), as the sweep wrote them."""
        if self.left_cap == "Cadd1":
            return int(left_on), int(right_on)
        return int(right_on), int(left_on)


def find_default_table(model: ToneModel, table_dir: Path = DEFAULT_TABLE_DIR) -> Path:
    for name in model.tables:
        candidate = table_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no frequency table found in {table_dir} (looked for {', '.join(model.tables)})")


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #

def _state(on: bool) -> str:
    return "ON" if on else "OFF"


def predict_tone(result: dict[str, Any], calibration: PotCalibration, table: FrequencyTable,
                 model: ToneModel) -> dict[str, Any]:
    """Turn one ``predict`` result (schema v2) into an Rp and frequency estimate."""
    if not isinstance(result, dict):
        raise ValueError("predict result must be a JSON object")
    if result.get("schema_version") != 2:
        raise ValueError(f"expected predict schema_version 2, got {result.get('schema_version')!r}")
    potentiometer = result.get("potentiometer")
    angle = potentiometer.get("angle_deg") if isinstance(potentiometer, dict) else None
    # The producer emits a JSON number in [0, 360). Normalize finite angles
    # from callers that use an equivalent signed or unwrapped convention.
    try:
        valid_angle = type(angle) in (int, float) and math.isfinite(angle)
    except OverflowError:
        valid_angle = False
    if not valid_angle:
        raise ValueError("potentiometer.angle_deg must be a finite JSON number")
    angle %= 360.0
    switches = result.get("switches")
    if not isinstance(switches, dict):
        raise ValueError("switches must be a JSON object")
    for side in ("left", "right"):
        entry = switches.get(side)
        if not isinstance(entry, dict) or not isinstance(entry.get("on"), bool):
            raise ValueError(f"switches.{side}.on must be a JSON boolean")
    left_on = switches["left"]["on"]
    right_on = switches["right"]["on"]

    offset = calibration.convention_offset_deg if model.add_convention_offset else 0.0
    half_typical = model.typical_deg + offset
    half_bound = model.bound_deg + offset

    rp_nominal = calibration.resistance(angle)
    rp_typical = calibration.resistance_range(angle, half_typical)
    rp_bound = calibration.resistance_range(angle, half_bound)

    key = model.table_key(left_on, right_on)
    keys = [key]
    mixed = left_on != right_on
    if mixed and not model.mapping_verified:
        keys.append((key[1], key[0]))  # the other possible switch-to-capacitor assignment

    k = model.correction_factor
    tol = model.capacitor_tolerance
    f_nominal = table.frequency(key, rp_nominal) * k

    def angle_range(rp_range: tuple[float, float]) -> tuple[float, float]:
        lows, highs = zip(*(table.frequency_range(kk, *rp_range) for kk in keys))
        return min(lows) * k, max(highs) * k

    f_typical = angle_range(rp_typical)
    f_bound = angle_range(rp_bound)
    nominal_all = [table.frequency(kk, rp_nominal) * k for kk in keys]
    f_caps = (min(nominal_all) / (1 + tol), max(nominal_all) / (1 - tol))
    f_combined = (f_bound[0] / (1 + tol), f_bound[1] / (1 - tol))
    f_combined_typical = (f_typical[0] / (1 + tol), f_typical[1] / (1 - tol))

    warnings: list[str] = []
    zone = calibration.zone(angle)
    if zone == "beyond end stops":
        warnings.append(f"Dial angle {angle:.1f} deg is outside the pot's end stops "
                        f"({calibration.end_stops_deg[0]:.1f}-{calibration.end_stops_deg[1]:.1f} deg); "
                        "the dial cannot point there, so the angle is probably wrong.")
    elif zone != "travel":
        warnings.append(f"Dial angle {angle:.1f} deg is in the {zone}; Rp is clamped to the end value.")
    if calibration.arc_crosses_cut(angle, half_bound):
        warnings.append("The angle uncertainty reaches across the gap between the end stops, "
                        "so the range may include both end values.")
    rp_low_table, rp_high_table = table.rp_span(key)
    # The table starts at 1 ohm (a 0-ohm SPICE resistor is invalid); ignore gaps that small.
    if rp_bound[0] < rp_low_table - TABLE_SPAN_SLACK_OHM or rp_bound[1] > rp_high_table + TABLE_SPAN_SLACK_OHM:
        warnings.append(f"Rp outside the table span ({rp_low_table:.0f}-{rp_high_table:.0f} ohm) "
                        "uses the nearest table value.")
    if table.provisional:
        warnings.append(f"Frequency table is provisional (simulator: {table.simulator}); "
                        "regenerate it with LTspice for the reference values.")
    if mixed and not model.mapping_verified:
        warnings.append("Which switch connects Cadd1 vs Cadd2 is unverified; the range covers both assignments.")
    if calibration.provisional:
        warnings.append("Angle-to-resistance calibration is provisional (hand-measured angles).")

    summary = (f"left {_state(left_on)}, right {_state(right_on)}, dial {angle:.1f}° "
               f"→ Rp {rp_bound[0] / 1000:.2f}–{rp_bound[1] / 1000:.2f} kΩ "
               f"→ {f_nominal:.0f} Hz ({f_combined[0]:.0f}–{f_combined[1]:.0f} Hz)")

    checks = table.metadata.get("checks", {})
    assumptions = [
        f"Angle → Rp uses {'a linear fit' if calibration.method == 'linear' else 'piecewise interpolation'} "
        f"of hand-measured calibration angles, clamped to {calibration.r_min:.0f}–{calibration.r_max:.0f} Ω "
        f"({'provisional' if calibration.provisional else 'final'}).",
        f"Dial angle error: ±{model.bound_deg:g}° bound (all 40 s03 photos), ±{model.typical_deg:g}° typical, "
        f"plus ±{offset:g}° for the calibration's different angle convention.",
        f"Timing capacitors (104K) are ±{tol:.0%} and are scaled together, so f moves by 1/(1 ± {tol:g}).",
        "The combined range is worst case: the angle-bound Rp range, then each end moved by the capacitor tolerance.",
        "10 kΩ and 1 kΩ resistors are taken as measured nominal; the other resistors are ±1%.",
        "Transistors are generic NPN models, not PN2222; that error is unknown and not included in any range.",
        f"Switch mapping: left → {model.left_cap}, right → {model.right_cap} "
        f"({'verified' if model.mapping_verified else 'unverified'}). OFF = 1 pF, ON = 100 nF; "
        "switch contact resistance is ignored.",
        f"Frequency correction factor {k:g} "
        f"({'default, no powered measurement yet' if k == 1.0 else 'from configuration'}).",
        f"Frequencies come from the {table.simulator} sweep table"
        f"{' (provisional)' if table.provisional else ''}, interpolated linearly in Rp.",
    ]
    if "max_error_of_1_over_k_capacitor_rule" in checks:
        assumptions.append(
            f"Sweep check: the 1/(1 ± tol) capacitor rule was within "
            f"{checks['max_error_of_1_over_k_capacitor_rule']:.2%} of simulated corners; "
            f"±1% resistor corners moved f by at most {checks['max_resistor_corner_shift']:.2%}.")

    return {
        "summary": summary,
        "input": {
            "image": result.get("image"),
            "angle_deg": angle,
            "left_on": left_on,
            "right_on": right_on,
            "probability_on": {
                "left": switches["left"].get("probability_on"),
                "right": switches["right"].get("probability_on"),
            },
        },
        "dial_zone": zone,
        "angle_half_width_deg": {"typical": half_typical, "bound": half_bound},
        "resistance_ohm": {
            "nominal": rp_nominal,
            "typical": list(rp_typical),
            "bound": list(rp_bound),
        },
        "table_rows_used": [{"Cadd1_on": bool(kk[0]), "Cadd2_on": bool(kk[1])} for kk in keys],
        "frequency_hz": {
            "nominal": f_nominal,
            "angle_typical": list(f_typical),
            "angle_bound": list(f_bound),
            "capacitor_tolerance_at_nominal_rp": list(f_caps),
            "combined_typical": list(f_combined_typical),
            "combined": list(f_combined),
            "combined_method": "worst case: min/max over the angle range (and both switch mappings when "
                               "unverified), then low end / (1 + tol) and high end / (1 - tol)",
        },
        "correction_factor": k,
        "table": {
            "path": table.source,
            "simulator": table.simulator,
            "simulator_version": table.metadata.get("simulator_version"),
            "provisional": table.provisional,
        },
        "calibration": {"path": calibration.source, "provisional": calibration.provisional},
        "warnings": warnings,
        "assumptions": assumptions,
    }


def format_text(prediction: dict[str, Any]) -> str:
    rp = prediction["resistance_ohm"]
    f = prediction["frequency_hz"]
    half = prediction["angle_half_width_deg"]
    lines = [
        prediction["summary"],
        f"  nominal Rp {rp['nominal'] / 1000:.2f} kΩ → {f['nominal']:.1f} Hz",
        f"  typical (±{half['typical']:g}°): Rp {rp['typical'][0] / 1000:.2f}–{rp['typical'][1] / 1000:.2f} kΩ "
        f"→ {f['angle_typical'][0]:.0f}–{f['angle_typical'][1]:.0f} Hz from angle; "
        f"{f['combined_typical'][0]:.0f}–{f['combined_typical'][1]:.0f} Hz with capacitors",
        f"  bound (±{half['bound']:g}°): Rp {rp['bound'][0] / 1000:.2f}–{rp['bound'][1] / 1000:.2f} kΩ "
        f"→ {f['angle_bound'][0]:.0f}–{f['angle_bound'][1]:.0f} Hz from angle; "
        f"{f['combined'][0]:.0f}–{f['combined'][1]:.0f} Hz with capacitors",
        f"  capacitors only (at nominal Rp): {f['capacitor_tolerance_at_nominal_rp'][0]:.0f}–"
        f"{f['capacitor_tolerance_at_nominal_rp'][1]:.0f} Hz",
        f"  table: {prediction['table']['simulator']}"
        f"{' (provisional)' if prediction['table']['provisional'] else ''}",
    ]
    if prediction["warnings"]:
        lines.append("Warnings:")
        lines += [f"  - {w}" for w in prediction["warnings"]]
    lines.append("Assumptions:")
    lines += [f"  - {a}" for a in prediction["assumptions"]]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("result_json", help="output of `oscillator-cv predict` (schema v2)")
    add_model_arguments(parser)
    parser.add_argument("--json", dest="json_output",
                        help="also write the full prediction as JSON to this path ('-' for stdout only)")


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--table", help="frequency table CSV (default: first found in data/tone/)")
    parser.add_argument("--calibration", default=str(DEFAULT_CALIBRATION), help="angle calibration JSON")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="tone model settings JSON")
    parser.add_argument("--correction", type=float,
                        help="override the frequency correction factor from the settings file")


def estimate_from_result(args: argparse.Namespace, result: dict[str, Any]) -> dict[str, Any]:
    model = ToneModel.load(Path(args.model))
    if args.correction is not None:
        if not args.correction > 0:
            raise ValueError("--correction must be positive")
        model.correction_factor = args.correction
    calibration = PotCalibration.load(Path(args.calibration))
    table_path = Path(args.table) if args.table else find_default_table(model, Path(args.model).parent)
    table = FrequencyTable.load(table_path)
    return predict_tone(result, calibration, table, model)


def run(args: argparse.Namespace) -> dict[str, Any]:
    result = json.loads(Path(args.result_json).read_text(encoding="utf-8"))
    prediction = estimate_from_result(args, result)
    if args.json_output == "-":
        print(json.dumps(prediction, indent=2, ensure_ascii=False))
    else:
        print(format_text(prediction))
        if args.json_output:
            Path(args.json_output).write_text(json.dumps(prediction, indent=2, ensure_ascii=False) + "\n",
                                              encoding="utf-8")
    return prediction


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="predict-tone", description="Predict the oscillator frequency "
                                     "range from one `oscillator-cv predict` result.")
    add_arguments(parser)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        run(args)
    except (ValueError, OSError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
