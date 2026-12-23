from __future__ import annotations

import re
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import Settings

BLOCKED_PATTERNS: list[tuple[str, str]] = [
    (r"\$system\b", "$system calls are blocked in the sandbox"),
    (r"\$fopen\b", "$fopen file I/O is blocked in the sandbox"),
    (r"\$writemem[bh]\b", "$writememb/$writememh calls are blocked in the sandbox"),
    (r"\$readmem[bh]\b", "$readmemb/$readmemh calls are blocked in the sandbox"),
    (r"`include\s+\"/", "absolute `include paths are blocked in the sandbox"),
    (r"`include\s+\".*\.\./", "parent-directory `include paths are blocked in the sandbox"),
    (r"\$value\$plusargs\b", "$value$plusargs is blocked in the sandbox"),
]

TOP_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]{0,63}$")
COMPILER_ERR_RE = re.compile(r"([^:\s]+):(\d+):\s*(error|syntax error|warning):\s*(.+)", re.I)
CHECK_PROBLEMS_RE = re.compile(r"Found and reported\s+(\d+)\s+problems?", re.I)
STAT_DLATCH_RE = re.compile(r"^\s*(\d+)\s+(\$_?dlatch\S*)\s*$", re.I | re.M)
STAT_DFF_RE = re.compile(r"^\s*(\d+)\s+(\$(?:_?dff|_?sdff|adff|sdff)\S*)\s*$", re.I | re.M)
WIRES_COUNT_RE = re.compile(r"Number of wires:\s*(\d+)", re.I)
CELLS_COUNT_RE = re.compile(r"Number of cells:\s*(\d+)", re.I)


class SandboxSecurityError(ValueError):
    """Raised when submitted RTL or testbench code violates sandbox rules."""


@dataclass
class SimResult:
    compiled: bool
    passed: bool
    exit_code: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    duration_ms: float = 0.0
    timed_out: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class YosysResult:
    ok: bool
    passed: bool
    exit_code: int
    latch_count: int = 0
    check_problems: int = 0
    wire_count: int = 0
    cell_count: int = 0
    dff_count: int = 0
    warnings: list[str] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    duration_ms: float = 0.0
    timed_out: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def validate_code_safety(code: str, label: str) -> None:
    for pattern, reason in BLOCKED_PATTERNS:
        if re.search(pattern, code, re.I):
            raise SandboxSecurityError(f"{label} rejected: {reason}")


def validate_top_module(top_module: str) -> None:
    if not TOP_MODULE_RE.match(top_module):
        raise SandboxSecurityError(f"Invalid top_module identifier: {top_module!r}")


def _extract_lines(text: str) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = COMPILER_ERR_RE.search(line)
        if m:
            sev = m.group(3).lower()
            if "error" in sev:
                errors.append(line)
            else:
                warnings.append(line)
        elif line.upper().startswith("FAIL") or "ERROR" in line.upper() or "MISMATCH" in line.upper():
            if "0 errors" not in line.lower() and "0 error" not in line.lower():
                errors.append(line)
        elif "warning:" in line.lower():
            warnings.append(line)
    return errors, warnings


def run_iverilog_sim(
    rtl_code: str,
    tb_code: str,
    top_module: str,
    settings: Settings,
) -> SimResult:
    """Compile and execute RTL + testbench with Icarus Verilog inside a temp directory."""
    validate_top_module(top_module)
    validate_code_safety(rtl_code, "RTL")
    validate_code_safety(tb_code, "Testbench")

    if not settings.iverilog_bin or not settings.vvp_bin:
        return SimResult(
            compiled=False,
            passed=False,
            exit_code=-1,
            errors=["iverilog or vvp executable not found in OSS_CAD_SUITE or PATH"],
        )

    t0 = time.perf_counter()
    env = settings.tool_env()

    with tempfile.TemporaryDirectory(prefix="rtl_wb_sim_") as tmp:
        tmp_path = Path(tmp)
        rtl_file = tmp_path / "dut.sv"
        tb_file = tmp_path / "tb.sv"
        out_vvp = tmp_path / "sim.vvp"
        rtl_file.write_text(rtl_code, encoding="utf-8")
        tb_file.write_text(tb_code, encoding="utf-8")

        try:
            comp = subprocess.run(
                [settings.iverilog_bin, "-g2012", "-Wall", "-o", str(out_vvp), str(rtl_file), str(tb_file)],
                capture_output=True,
                text=True,
                timeout=settings.tool_timeout_sec,
                env=env,
                cwd=tmp,
                shell=False,
            )
        except subprocess.TimeoutExpired:
            return SimResult(
                compiled=False,
                passed=False,
                exit_code=-1,
                errors=[f"iverilog compile timed out after {settings.tool_timeout_sec}s"],
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                timed_out=True,
            )

        comp_out = (comp.stdout or "") + "\n" + (comp.stderr or "")
        comp_errors, comp_warnings = _extract_lines(comp_out)
        if comp.returncode != 0:
            if not comp_errors:
                comp_errors = [comp_out.strip() or f"iverilog exited with code {comp.returncode}"]
            return SimResult(
                compiled=False,
                passed=False,
                exit_code=comp.returncode,
                errors=comp_errors[:25],
                warnings=comp_warnings[:25],
                stdout=(comp.stdout or "")[-3000:],
                stderr=(comp.stderr or "")[-3000:],
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

        try:
            run = subprocess.run(
                [settings.vvp_bin, str(out_vvp)],
                capture_output=True,
                text=True,
                timeout=settings.tool_timeout_sec,
                env=env,
                cwd=tmp,
                shell=False,
            )
        except subprocess.TimeoutExpired:
            return SimResult(
                compiled=True,
                passed=False,
                exit_code=-1,
                errors=[f"vvp simulation timed out after {settings.tool_timeout_sec}s"],
                warnings=comp_warnings[:25],
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                timed_out=True,
            )

        stdout = run.stdout or ""
        stderr = run.stderr or ""
        run_errors, run_warnings = _extract_lines(stdout + "\n" + stderr)
        all_warnings = (comp_warnings + run_warnings)[:25]

        has_pass = any(ln.strip().startswith("PASS") for ln in stdout.splitlines())
        has_fail = any(
            ln.strip().startswith("FAIL") or "FATAL" in ln.upper() or "MISMATCH" in ln.upper()
            for ln in stdout.splitlines()
        )
        passed = run.returncode == 0 and has_pass and not has_fail and not run_errors

        return SimResult(
            compiled=True,
            passed=passed,
            exit_code=run.returncode,
            errors=run_errors[:25],
            warnings=all_warnings,
            stdout=stdout[-3000:],
            stderr=stderr[-3000:],
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )


def run_yosys_check(
    rtl_code: str,
    top_module: str,
    settings: Settings,
) -> YosysResult:
    """Elaborate RTL with Yosys and flag inferred latches or structural check errors."""
    validate_top_module(top_module)
    validate_code_safety(rtl_code, "RTL")

    if not settings.yosys_bin:
        return YosysResult(
            ok=False,
            passed=False,
            exit_code=-1,
            warnings=["yosys executable not found in OSS_CAD_SUITE or PATH"],
        )

    t0 = time.perf_counter()
    env = settings.tool_env()

    with tempfile.TemporaryDirectory(prefix="rtl_wb_yosys_") as tmp:
        rtl_file = Path(tmp) / "dut.sv"
        rtl_file.write_text(rtl_code, encoding="utf-8")
        rtl_arg = str(rtl_file).replace("\\", "/")
        script = f'read_verilog -sv "{rtl_arg}"; prep -top {top_module}; opt_clean; check; stat'

        try:
            proc = subprocess.run(
                [settings.yosys_bin, "-p", script],
                capture_output=True,
                text=True,
                timeout=settings.tool_timeout_sec,
                env=env,
                cwd=tmp,
                shell=False,
            )
        except subprocess.TimeoutExpired:
            return YosysResult(
                ok=False,
                passed=False,
                exit_code=-1,
                warnings=[f"yosys timed out after {settings.tool_timeout_sec}s"],
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                timed_out=True,
            )

        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        combined = stdout + "\n" + stderr

        if proc.returncode != 0:
            err_lines = [
                ln.strip()
                for ln in combined.splitlines()
                if "error" in ln.lower() or "syntax" in ln.lower()
            ]
            return YosysResult(
                ok=False,
                passed=False,
                exit_code=proc.returncode,
                warnings=(err_lines or [f"yosys exited with code {proc.returncode}"])[:20],
                stdout=stdout[-3000:],
                stderr=stderr[-3000:],
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Parse the final `stat` section emitted after the last `=== <top_module> ===` banner.
        stat_section = stdout
        banner_matches = list(re.finditer(rf"===\s*{re.escape(top_module)}\s*===", stdout))
        if banner_matches:
            stat_section = stdout[banner_matches[-1].end() :]

        latch_count = sum(int(m.group(1)) for m in STAT_DLATCH_RE.finditer(stat_section))
        inferred_mentions = [
            ln.strip()
            for ln in combined.splitlines()
            if "latch inferred" in ln.lower() and "no latch inferred" not in ln.lower()
        ]
        if inferred_mentions and latch_count == 0:
            latch_count = len(inferred_mentions)

        check_problems = 0
        prob_matches = list(CHECK_PROBLEMS_RE.finditer(combined))
        if prob_matches:
            check_problems = int(prob_matches[-1].group(1))

        wire_count = 0
        m_wires = list(WIRES_COUNT_RE.finditer(stdout))
        if m_wires:
            wire_count = int(m_wires[-1].group(1))

        cell_count = 0
        m_cells = list(CELLS_COUNT_RE.finditer(stdout))
        if m_cells:
            cell_count = int(m_cells[-1].group(1))

        dff_count = sum(int(m.group(1)) for m in STAT_DFF_RE.finditer(stat_section))

        warnings = [
            ln.strip()
            for ln in combined.splitlines()
            if (
                "warning:" in ln.lower()
                or ("latch inferred" in ln.lower() and "no latch inferred" not in ln.lower())
                or "conflict" in ln.lower()
            )
        ][:20]

        passed = latch_count == 0 and check_problems == 0

        return YosysResult(
            ok=True,
            passed=passed,
            exit_code=proc.returncode,
            latch_count=latch_count,
            check_problems=check_problems,
            wire_count=wire_count,
            cell_count=cell_count,
            dff_count=dff_count,
            warnings=warnings,
            stdout=stdout[-3000:],
            stderr=stderr[-3000:],
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )
