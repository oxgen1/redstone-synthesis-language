"""CSV / JSON test vector runner for `rslc test` (no Python boilerplate required)."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from .layout import CompiledCircuit
from .simulator import RedstoneSimulator


@dataclass
class TestResult:
    passed: int
    failed: int
    failures: list[str]


def _parse_int(raw: str | int) -> int:
    if isinstance(raw, int):
        return raw
    return int(str(raw).strip().replace("_", ""), 0)


def _port_sets(circuit: CompiledCircuit) -> tuple[set[str], set[str]]:
    return {p.name for p in circuit.input_pins}, {p.name for p in circuit.output_pins}


def run_csv_vectors(circuit: CompiledCircuit, path: Path, verbose: bool = False) -> TestResult:
    in_names, out_names = _port_sets(circuit)
    sim = RedstoneSimulator(circuit)
    sim.run_until_stable()

    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"No rows found in {path}")
    rows = list(csv.reader(lines))
    headers = [h.strip() for h in rows[0]]
    for h in headers:
        if h not in in_names and h not in out_names and h != "pulse" and h != "name":
            raise ValueError(f"Unknown column {h!r} in {path} (inputs={sorted(in_names)}, outputs={sorted(out_names)})")

    passed = 0
    failed = 0
    failures: list[str] = []

    for r_idx, row in enumerate(rows[1:], start=2):
        vals = {headers[i]: (row[i].strip() if i < len(row) else "") for i in range(len(headers))}
        label = vals.get("name") or f"row {r_idx}"
        pulse_clk = vals.get("pulse", "")

        to_set: dict[str, int] = {}
        for h in headers:
            if h in in_names:
                v = vals[h]
                if not v or v == "*":
                    continue
                if v.lower() == "pulse":
                    pulse_clk = h
                else:
                    to_set[h] = _parse_int(v)
        if to_set:
            sim.set_inputs(**to_set)
            sim.run_until_stable()

        if pulse_clk:
            sim.set_input(pulse_clk, 1)
            sim.run_until_stable()
            sim.set_input(pulse_clk, 0)
            sim.run_until_stable()

        mismatches: list[str] = []
        for h in headers:
            if h in out_names:
                v = vals[h]
                if not v or v == "*":
                    continue
                exp = _parse_int(v)
                got = sim.get_output(h)
                if got != exp:
                    mismatches.append(f"{h}: got {got} ({got:#x}), expected {exp} ({exp:#x})")

        if mismatches:
            failed += 1
            msg = f"FAIL [{label}]: " + "; ".join(mismatches)
            failures.append(msg)
            print(msg)
        else:
            passed += 1
            if verbose:
                print(f"PASS [{label}]")

    return TestResult(passed, failed, failures)


def run_json_vectors(circuit: CompiledCircuit, path: Path, verbose: bool = False) -> TestResult:
    in_names, out_names = _port_sets(circuit)
    raw = json.loads(path.read_text(encoding="utf-8"))
    steps = raw if isinstance(raw, list) else raw.get("steps", [])

    sim = RedstoneSimulator(circuit)
    sim.run_until_stable()

    passed = 0
    failed = 0
    failures: list[str] = []

    for idx, step in enumerate(steps, start=1):
        label = step.get("name") or f"step {idx}"
        repeat = int(step.get("repeat", 1))
        to_set = {k: _parse_int(v) for k, v in step.get("set", {}).items()}
        for k in to_set:
            if k not in in_names:
                raise ValueError(f"Unknown input port {k!r} in {label}")
        if to_set:
            sim.set_inputs(**to_set)
            sim.run_until_stable()

        pulse = step.get("pulse")
        if pulse:
            if pulse not in in_names:
                raise ValueError(f"Unknown pulse clock port {pulse!r} in {label}")
            for _ in range(repeat):
                sim.set_input(pulse, 1)
                sim.run_until_stable()
                sim.set_input(pulse, 0)
                sim.run_until_stable()

        mismatches: list[str] = []
        for k, v in step.get("expect", {}).items():
            if k not in out_names:
                raise ValueError(f"Unknown output port {k!r} in {label}")
            if v == "*" or v is None:
                continue
            exp = _parse_int(v)
            got = sim.get_output(k)
            if got != exp:
                mismatches.append(f"{k}: got {got} ({got:#x}), expected {exp} ({exp:#x})")

        if mismatches:
            failed += 1
            msg = f"FAIL [{label}]: " + "; ".join(mismatches)
            failures.append(msg)
            print(msg)
        else:
            passed += 1
            if verbose:
                print(f"PASS [{label}]")

    return TestResult(passed, failed, failures)


def run_vectors(circuit: CompiledCircuit, path: Path, verbose: bool = False) -> TestResult:
    if path.suffix.lower() == ".json":
        return run_json_vectors(circuit, path, verbose=verbose)
    return run_csv_vectors(circuit, path, verbose=verbose)
