"""Sweep the v8 oscillator once and write the Rp -> frequency table used by ``predict-tone``.

The script edits a copy of ``ltspice/analog-oscillator-v8.asc`` for each run:

- the button pulse is removed (``VBTN`` is held at 0 V, so the button stays released);
- ``.tran`` is shortened to 0.2 s, which covers startup plus a 10-period window;
- a single ``.meas`` (``tsweep``) times 10 rising crossings of ``V(O1)`` at 2.5 V
  starting at ``t = 50 ms``; the frequency is ``10 / tsweep``.

Rp runs from 1 ohm (a 0-ohm resistor is not a valid SPICE element; the meter read
1 ohm at the end stop) to 9.45 kohm, for all four switch combinations. An OFF switch
is 1 pF and an ON switch is 100 nF, as in the schematic. ``s_left`` drives ``Cadd1``
(C4) and ``s_right`` drives ``Cadd2`` (C5); that mapping is an assumption until the
no-power continuity check is done (see the sidecar JSON for the swap check).

Output: a CSV with columns ``Rp,s_left,s_right,freq_hz`` and a sidecar
``<output>.json`` that records the simulator, its version, the settings, and the
checks.

Running LTspice on Windows (reference table)
--------------------------------------------
From the repository root in PowerShell, with LTspice installed in its default
location::

    uv run --with "PyLTSpice>=5" python scripts\\sweep_frequency.py --simulator ltspice

This writes ``data\\tone\\frequency-table-ltspice.csv`` (and ``.json``), which
``predict-tone`` uses by default. Add
``--checks`` to also run the capacitor/resistor tolerance corners and the
reference-run comparison (101 more runs). If LTspice is not found, pass
``--exe "C:\\Program Files\\ADI\\LTspice\\LTspice.exe"``. Each run
launches LTspice once, so the full sweep takes several minutes.

Running ngspice (provisional table, Linux/macOS/Windows)
--------------------------------------------------------
::

    python scripts/sweep_frequency.py --simulator ngspice --checks

The ``.asc`` file is converted to a SPICE netlist by the small converter below
(only the symbols this schematic uses are supported). ngspice's default NPN
model is not guaranteed to match LTspice's, so this table is marked provisional.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMATIC = REPO_ROOT / "ltspice" / "analog-oscillator-v8.asc"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "tone"

R_TOTAL_OHM = 9450.0
R_MIN_OHM = 1.0
C_OFF = 1e-12
C_ON = 100e-9
TRAN_STOP_S = 0.2
MEAS_DELAY_S = 0.05
MEAS_PERIODS = 10
MAX_STEP = "20u"

# The LTspice reference run in ltspice/simulation-results.txt (Rp = 5.1k, both open).
REFERENCE_RP = 5100.0
REFERENCE_FREQ_HZ = 389.428073327

# Parts with a +/-1% datasheet tolerance that were not measured. The 10 kohm and
# 1 kohm parts measured nominal and stay fixed. RBUZ is a buzzer substitute.
# Plain numbers (not 1Meg etc.) so the {value*k} expressions parse the same in both simulators.
ONE_PERCENT_RESISTORS = {"R5": "2e3", "R7": "2e3", "R8": "20e3", "R9": "1e6", "R13": "100", "R15": "330"}
# 104K ceramics (+/-10%). C4/C5 are the switched 100 nF parts.
CERAMIC_CAPS = {"C1": "100e-9", "C2": "100e-9", "C3": "100e-9"}

COMBOS = [(0, 0), (1, 0), (0, 1), (1, 1)]


# --------------------------------------------------------------------------- #
# Schematic editing
# --------------------------------------------------------------------------- #

def read_asc(path: Path) -> str:
    # LTspice writes this file in Latin-1 (the "µ" in 300µ is byte 0xB5).
    return path.read_text(encoding="latin-1")


def set_component_values(asc_text: str, values: dict[str, str]) -> str:
    """Rewrite ``SYMATTR Value`` for the given instance names."""
    lines = asc_text.splitlines()
    current = None
    seen = set()
    for index, line in enumerate(lines):
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0] == "SYMBOL":
            current = None
        elif tokens[0] == "SYMATTR" and len(tokens) >= 3 and tokens[1] == "InstName":
            current = tokens[2]
        elif tokens[0] == "SYMATTR" and len(tokens) >= 2 and tokens[1] == "Value" and current in values:
            lines[index] = f"SYMATTR Value {values[current]}"
            seen.add(current)
    missing = set(values) - seen
    if missing:
        raise ValueError(f"components not found in schematic: {sorted(missing)}")
    return "\n".join(lines) + "\n"


def replace_directives(asc_text: str, directives: list[str]) -> str:
    """Replace the schematic's SPICE directive block (the TEXT line starting with ``!``)."""
    lines = asc_text.splitlines()
    directive_rows = [i for i, line in enumerate(lines) if line.startswith("TEXT ") and " !" in line]
    if len(directive_rows) != 1:
        raise ValueError(f"expected one directive block, found {len(directive_rows)}")
    row = directive_rows[0]
    prefix = lines[row].split(" !", 1)[0]
    lines[row] = prefix + " !" + "\\n".join(directives)
    return "\n".join(lines) + "\n"


def sweep_directives(simulator: str, rp: float, cadd1: float, cadd2: float, kc: float, kr: float) -> list[str]:
    if simulator == "ltspice":
        tran = f".tran 0 {TRAN_STOP_S} 0 {MAX_STEP} startup"
    else:
        tran = f".tran {MAX_STEP} {TRAN_STOP_S} 0 {MAX_STEP}"
    return [
        f".param Rp={rp:.6g} Cadd1={cadd1 * kc:.6g} Cadd2={cadd2 * kc:.6g} kc={kc:.6g} kr={kr:.6g}",
        "; Sweep variant: button released (no pulse), short transient.",
        "VBTN BTN 0 0",
        ".model SWMOD SW(Ron=0.1 Roff=1G Vt=2 Vh=0)",
        ".model DRED D(Is=2e-20 N=2 Rs=10)",
        ".options method=gear gmin=1n cshunt=1p",
        tran,
        ".ic V(O1)=4.8 V(O2)=0.2",
        (
            f".meas tran tsweep TRIG V(O1) VAL=2.5 RISE=1 TD={MEAS_DELAY_S} "
            f"TARG V(O1) VAL=2.5 RISE={MEAS_PERIODS + 1} TD={MEAS_DELAY_S}"
        ),
    ]


def build_variant(base_asc: str, simulator: str, rp: float, s_left: int, s_right: int,
                  kc: float = 1.0, kr: float = 1.0) -> str:
    cadd1 = C_ON if s_left else C_OFF
    cadd2 = C_ON if s_right else C_OFF
    values = {name: f"{{{value}*kc}}" for name, value in CERAMIC_CAPS.items()}
    values.update({name: f"{{{value}*kr}}" for name, value in ONE_PERCENT_RESISTORS.items()})
    text = set_component_values(base_asc, values)
    return replace_directives(text, sweep_directives(simulator, rp, cadd1, cadd2, kc, kr))


# --------------------------------------------------------------------------- #
# .asc -> SPICE netlist (ngspice path only)
# --------------------------------------------------------------------------- #

# Pin offsets for LTspice's built-in symbols at rotation R0, in SPICE node order.
SYMBOL_PINS = {
    "res": [(16, 16), (16, 96)],
    "cap": [(16, 0), (16, 64)],
    "voltage": [(0, 16), (0, 96)],
    "npn": [(64, 0), (0, 48), (64, 96)],
    "diode": [(16, 0), (16, 64)],
    "sw": [(0, 16), (0, 96), (-48, 80), (-48, 32)],
}


def _rotate(point: tuple[int, int], rotation: str) -> tuple[int, int]:
    x, y = point
    table = {
        "R0": (x, y), "R90": (-y, x), "R180": (-x, -y), "R270": (y, -x),
        "M0": (-x, y), "M90": (-y, -x), "M180": (x, -y), "M270": (y, x),
    }
    return table[rotation]


@dataclass
class _Symbol:
    kind: str
    x: int
    y: int
    rotation: str
    attrs: dict


def asc_to_netlist(asc_text: str, title: str = "analog-oscillator-v8 sweep") -> str:
    wires: list[tuple[int, int, int, int]] = []
    flags: list[tuple[int, int, str]] = []
    symbols: list[_Symbol] = []
    directives: list[str] = []
    current = None
    for line in asc_text.splitlines():
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0] == "WIRE":
            wires.append(tuple(int(v) for v in tokens[1:5]))
        elif tokens[0] == "FLAG":
            flags.append((int(tokens[1]), int(tokens[2]), tokens[3]))
        elif tokens[0] == "SYMBOL":
            current = _Symbol(tokens[1], int(tokens[2]), int(tokens[3]), tokens[4], {})
            symbols.append(current)
        elif tokens[0] == "SYMATTR" and current is not None:
            parts = line.split(None, 2)
            current.attrs[parts[1]] = parts[2] if len(parts) > 2 else ""
        elif tokens[0] == "TEXT" and " !" in line:
            directives.extend(line.split(" !", 1)[1].split("\\n"))

    parent: dict = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        parent[find(a)] = find(b)

    points = set()
    for x1, y1, x2, y2 in wires:
        union((x1, y1), (x2, y2))
        points |= {(x1, y1), (x2, y2)}
    pin_points: dict[str, list[tuple[int, int]]] = {}
    for sym in symbols:
        if sym.kind not in SYMBOL_PINS:
            raise ValueError(f"unsupported symbol '{sym.kind}' ({sym.attrs.get('InstName')})")
        pins = []
        for offset in SYMBOL_PINS[sym.kind]:
            dx, dy = _rotate(offset, sym.rotation)
            pins.append((sym.x + dx, sym.y + dy))
        pin_points[sym.attrs["InstName"]] = pins
        points |= set(pins)
    points |= {(x, y) for x, y, _ in flags}
    # A point that lands on a wire segment joins that wire's net.
    for point in points:
        for x1, y1, x2, y2 in wires:
            on_vertical = x1 == x2 == point[0] and min(y1, y2) <= point[1] <= max(y1, y2)
            on_horizontal = y1 == y2 == point[1] and min(x1, x2) <= point[0] <= max(x1, x2)
            if on_vertical or on_horizontal:
                union(point, (x1, y1))

    names: dict = {}
    for x, y, name in flags:
        root = find((x, y))
        if root in names and names[root] != name:
            raise ValueError(f"net has two names: {names[root]} and {name}")
        names[root] = name
    counter = [0]

    def net(point):
        root = find(point)
        if root not in names:
            counter[0] += 1
            names[root] = f"N{counter[0]:03d}"
        return names[root]

    out = [f"* {title}", "* Generated from the LTspice schematic by scripts/sweep_frequency.py"]
    for sym in symbols:
        inst = sym.attrs["InstName"]
        nodes = " ".join(net(p) for p in pin_points[inst])
        value = sym.attrs.get("Value", "").replace("\u00b5", "u")
        if sym.kind == "npn":
            value = value or "NPN"
        out.append(f"{inst} {nodes} {value}")
    for directive in directives:
        directive = directive.strip()
        if not directive or directive.startswith(";"):
            continue
        out.append(directive.replace("\u00b5", "u"))
    # LTspice has a built-in default "NPN" model; ngspice needs it declared.
    out.append(".model NPN NPN")
    out.append(".end")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- #
# Simulator back ends
# --------------------------------------------------------------------------- #

_FLOAT = r"([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)"


def parse_tsweep(text: str) -> float | None:
    # ngspice: "tsweep = 2.49e-02 targ= ... trig= ..."; LTspice: "tsweep=0.0249 FROM ... TO ..."
    match = re.search(r"^\s*tsweep\s*[:=]\s*" + _FLOAT, text, re.IGNORECASE | re.MULTILINE)
    if match:
        return float(match.group(1))
    return None


def _read_log(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xfe") or (len(raw) > 1 and raw[1:2] == b"\x00"):
        return raw.decode("utf-16-le", errors="replace")
    return raw.decode("utf-8", errors="replace")


class NgspiceBackend:
    name = "ngspice"

    def __init__(self, work_dir: Path, exe: str | None = None):
        self.work_dir = work_dir
        self.exe = exe or shutil.which("ngspice")
        if not self.exe:
            raise SystemExit("ngspice not found on PATH")

    def version(self) -> str:
        result = subprocess.run([self.exe, "--version"], capture_output=True, text=True)
        for line in (result.stdout + result.stderr).splitlines():
            if "ngspice" in line.lower() and any(ch.isdigit() for ch in line):
                return line.strip().strip("*").strip()
        return "ngspice (version unknown)"

    def period(self, asc_text: str, run_name: str) -> float | None:
        netlist = self.work_dir / f"{run_name}.cir"
        netlist.write_text(asc_to_netlist(asc_text), encoding="utf-8")
        result = subprocess.run([self.exe, "-b", str(netlist)], capture_output=True, text=True, timeout=600)
        (self.work_dir / f"{run_name}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        return parse_tsweep(result.stdout)


class LtspiceBackend:
    name = "ltspice"

    def __init__(self, work_dir: Path, exe: str | None = None):
        try:  # imported lazily so the rest of the project never needs PyLTSpice
            from PyLTSpice import LTspice, SimRunner
        except ImportError as exc:  # pragma: no cover - depends on the local machine
            raise SystemExit("PyLTSpice is required: uv run --with \"PyLTSpice>=5\" python scripts/sweep_frequency.py ...") from exc
        if exe:
            LTspice = LTspice.create_from(Path(exe))
        self.work_dir = work_dir
        self.runner = SimRunner(simulator=LTspice, output_folder=str(work_dir), parallel_sims=1)
        self._version = "LTspice (version unknown)"

    def version(self) -> str:
        return self._version

    def period(self, asc_text: str, run_name: str) -> float | None:
        asc_path = self.work_dir / f"{run_name}-in.asc"
        asc_path.write_text(asc_text, encoding="latin-1")
        raw_file, log_file = self.runner.run_now(asc_path, run_filename=f"{run_name}.asc")
        if raw_file and Path(raw_file).exists():
            Path(raw_file).unlink()  # the .raw waveform is not needed
        if not log_file or not Path(log_file).exists():
            return None
        log = _read_log(Path(log_file))
        version = re.search(r"^LTspice [0-9.]+(?: for [^\r\n]+)?", log.lstrip("\ufeff"), re.MULTILINE)
        if version:
            self._version = version.group()
        return parse_tsweep(log)


# --------------------------------------------------------------------------- #
# Sweep
# --------------------------------------------------------------------------- #

def rp_grid(steps: int) -> list[float]:
    values = [R_TOTAL_OHM * i / (steps - 1) for i in range(steps)]
    values[0] = R_MIN_OHM
    return values


def run_point(backend, base_asc: str, rp: float, s_left: int, s_right: int, kc=1.0, kr=1.0, tag="") -> float:
    text = build_variant(base_asc, backend.name, rp, s_left, s_right, kc=kc, kr=kr)
    name = f"rp{rp:07.1f}_l{s_left}_r{s_right}{tag}".replace(".", "p")
    period = backend.period(text, name)
    if period is None or not period > 0:
        raise RuntimeError(f"measurement failed for {name}; see {backend.work_dir / name}.log")
    return MEAS_PERIODS / period


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--simulator", choices=["ltspice", "ngspice"], default="ltspice")
    parser.add_argument("--schematic", type=Path, default=DEFAULT_SCHEMATIC)
    parser.add_argument("--output", type=Path, help="CSV path (default data/tone/frequency-table-<simulator>.csv)")
    parser.add_argument("--steps", type=int, default=50, help="Rp points from 1 ohm to 9.45 kohm (default 50)")
    parser.add_argument("--work-dir", type=Path, help="where per-run files go (default: a temporary folder)")
    parser.add_argument("--exe", help="path to the simulator executable")
    parser.add_argument("--checks", action="store_true",
                        help="also run tolerance corners and the reference-run comparison")
    parser.add_argument("--dump-netlist", action="store_true",
                        help="print the converted nominal netlist (ngspice path) and exit")
    args = parser.parse_args(argv)

    base_asc = read_asc(args.schematic)
    if args.dump_netlist:
        print(asc_to_netlist(build_variant(base_asc, "ngspice", REFERENCE_RP, 0, 0)), end="")
        return

    output = args.output or DEFAULT_OUTPUT_DIR / f"frequency-table-{args.simulator}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    if args.work_dir:
        work_dir = args.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp = tempfile.TemporaryDirectory(prefix="tone-sweep-")
        work_dir = Path(temp.name)

    exe = args.exe
    backend = LtspiceBackend(work_dir, exe) if args.simulator == "ltspice" else NgspiceBackend(work_dir, exe)

    grid = rp_grid(args.steps)
    rows = []
    total = len(grid) * len(COMBOS)
    for s_left, s_right in COMBOS:
        for rp in grid:
            freq = run_point(backend, base_asc, rp, s_left, s_right)
            rows.append({"Rp": rp, "s_left": s_left, "s_right": s_right, "freq_hz": freq})
            print(f"[{len(rows):3d}/{total}] Rp={rp:7.1f} left={s_left} right={s_right} -> {freq:9.3f} Hz",
                  file=sys.stderr)

    csv_buffer = io.StringIO()
    writer = csv.writer(csv_buffer, lineterminator="\n")
    writer.writerow(["Rp", "s_left", "s_right", "freq_hz"])
    for row in rows:
        writer.writerow([f"{row['Rp']:.1f}", row["s_left"], row["s_right"], f"{row['freq_hz']:.4f}"])
    csv_bytes = csv_buffer.getvalue().encode("utf-8")

    by_combo = {combo: [r["freq_hz"] for r in rows if (r["s_left"], r["s_right"]) == combo] for combo in COMBOS}
    swap_diffs = [abs(a - b) / ((a + b) / 2) for a, b in zip(by_combo[(1, 0)], by_combo[(0, 1)])]
    metadata = {
        "table": output.name,
        "csv_sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "simulator": backend.name,
        "simulator_version": backend.version(),
        "provisional": backend.name != "ltspice",
        "generated": date.today().isoformat(),
        "schematic": "ltspice/analog-oscillator-v8.asc",
        "columns": {"Rp": "ohm, R6 between +5 V and node T", "s_left": "1 = ON", "s_right": "1 = ON",
                    "freq_hz": "oscillator frequency at V(O1), mean of 10 periods"},
        "switch_mapping_assumed": {"s_left": "Cadd1 (C4, parallel to C1)", "s_right": "Cadd2 (C5, parallel to C2)"},
        "switch_capacitance_f": {"off": C_OFF, "on": C_ON},
        "rp_min_ohm_note": "Rp grid starts at 1 ohm instead of 0 (meter read 1 ohm at the end stop)",
        "settings": {
            "tran_stop_s": TRAN_STOP_S, "max_step": MAX_STEP, "measure_start_s": MEAS_DELAY_S,
            "measured_periods": MEAS_PERIODS, "button": "released (VBTN held at 0 V, no pulse)",
            "options": "method=gear gmin=1n cshunt=1p", "ic": "V(O1)=4.8 V(O2)=0.2",
            "transistor_model": "generic default NPN (not PN2222)",
        },
        "swap_check": {
            "description": "relative difference between (left ON, right OFF) and (left OFF, right ON) "
                           "at each Rp, i.e. the effect of swapping Cadd1 and Cadd2",
            "max_relative_difference": max(swap_diffs),
            "mean_relative_difference": sum(swap_diffs) / len(swap_diffs),
        },
    }

    if args.checks:
        metadata["checks"] = run_checks(backend, base_asc)

    sidecar = output.with_suffix(".json")
    with tempfile.TemporaryDirectory(prefix=".tone-table-", dir=output.parent) as staging:
        staged_csv = Path(staging) / "table.csv"
        staged_json = Path(staging) / "table.json"
        staged_csv.write_bytes(csv_bytes)
        staged_json.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staged_csv.replace(output)
        staged_json.replace(sidecar)
    print(f"wrote {output} and {output.with_suffix('.json')}", file=sys.stderr)
    print(f"swap check: max |f(L1,R0) - f(L0,R1)| / f = {max(swap_diffs):.4%}", file=sys.stderr)
    if temp:
        temp.cleanup()


def run_checks(backend, base_asc: str) -> dict:
    """Tolerance corners at a few Rp points, plus the LTspice reference comparison."""
    check_rp = [R_MIN_OHM, 2362.5, 4725.0, 7087.5, R_TOTAL_OHM]
    corners = []
    worst_cap_rule = 0.0
    worst_resistor = 0.0
    for s_left, s_right in COMBOS:
        for rp in check_rp:
            nominal = run_point(backend, base_asc, rp, s_left, s_right, tag="_nom")
            entry = {"Rp": rp, "s_left": s_left, "s_right": s_right, "nominal_hz": nominal}
            for kc in (0.9, 1.1):
                freq = run_point(backend, base_asc, rp, s_left, s_right, kc=kc, tag=f"_kc{kc}")
                entry[f"caps_x{kc}_hz"] = freq
                worst_cap_rule = max(worst_cap_rule, abs(freq / (nominal / kc) - 1))
            for kr in (0.99, 1.01):
                freq = run_point(backend, base_asc, rp, s_left, s_right, kr=kr, tag=f"_kr{kr}")
                entry[f"resistors_x{kr}_hz"] = freq
                worst_resistor = max(worst_resistor, abs(freq / nominal - 1))
            corners.append(entry)
            print(f"check Rp={rp:7.1f} left={s_left} right={s_right}: {entry}", file=sys.stderr)
    reference = run_point(backend, base_asc, REFERENCE_RP, 0, 0, tag="_ref")
    return {
        "capacitor_corners": "C1, C2, C3 and the ON switch capacitors scaled together by 0.9 and 1.1 (104K, +/-10%)",
        "resistor_corners": "R5, R7, R8, R9, R13, R15 scaled together by 0.99 and 1.01 (untested, +/-1%)",
        "max_error_of_1_over_k_capacitor_rule": worst_cap_rule,
        "max_resistor_corner_shift": worst_resistor,
        "corners": corners,
        "reference_run": {
            "Rp": REFERENCE_RP, "s_left": 0, "s_right": 0,
            "this_simulator_hz": reference,
            "ltspice_reference_hz": REFERENCE_FREQ_HZ,
            "relative_difference": reference / REFERENCE_FREQ_HZ - 1,
            "note": "LTspice value from ltspice/simulation-results.txt (12 s run, single period at t = 5 s)",
        },
    }


if __name__ == "__main__":
    main()
