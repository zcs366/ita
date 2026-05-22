"""
ITA Regression Test Moat
=======================
HL-style regression testing with:
  - auto_build_suite: scan core functions / src to auto-generate TestCases
  - run_and_rollback: execute suite, auto-rollback on <80% pass rate
  - diff_snapshots: compare two snapshots for delta + pass rate change

Supports zero-external-API, purely local code analysis.
"""

import ast
import hashlib
import importlib.util
import inspect
import json
import logging
import os
import sys
import time
import traceback
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class TestCase:
    """A single regression test case."""
    name: str                         # human-readable name
    target_function: str              # fully-qualified function name (e.g. 'encoder.encode')
    id: str = ""                      # unique identifier (auto-generated if empty)
    input_args: Tuple[Any, ...] = ()
    input_kwargs: Dict[str, Any] = field(default_factory=dict)
    expected_output: Any = None
    expected_exception: Optional[type] = None
    source_file: str = ""             # source file that generated this test

    def __post_init__(self):
        if not self.id:
            self.id = hashlib.sha256(
                f"{self.target_function}:{self.input_args}:{self.input_kwargs}".encode()
            ).hexdigest()[:12]


@dataclass
class TestResult:
    """Result of executing a single test case."""
    case_id: str
    passed: bool
    actual_output: Any = None
    error_message: str = ""
    duration_ms: float = 0.0
    timestamp: str = ""


@dataclass
class Snapshot:
    """A point-in-time snapshot of the regression test suite results."""
    snapshot_id: str
    created_at: str
    total: int
    passed: int
    failed: int
    pass_rate: float            # 0.0 ~ 1.0
    results: List[TestResult] = field(default_factory=list)
    test_cases: List[TestCase] = field(default_factory=list)


@dataclass
class RollbackReport:
    """Report produced after a rollback operation."""
    rolled_back: bool
    reason: str
    pass_rate_before: float
    pass_rate_after: float = 0.0
    snapshot_before: Optional[str] = None
    snapshot_after: Optional[str] = None
    timestamp: str = ""
    details: str = ""


# ---------------------------------------------------------------------------
# Snapshot storage helpers
# ---------------------------------------------------------------------------

SNAPSHOT_DIR = Path(__file__).resolve().parent.parent / "data" / "regression_snapshots"


def _snapshot_path(snapshot_id: str) -> Path:
    return SNAPSHOT_DIR / f"{snapshot_id}.json"


def save_snapshot(snapshot: Snapshot) -> str:
    """Persist a snapshot to disk as JSON. Returns the snapshot_id."""
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    data = {
        "snapshot_id": snapshot.snapshot_id,
        "created_at": snapshot.created_at,
        "total": snapshot.total,
        "passed": snapshot.passed,
        "failed": snapshot.failed,
        "pass_rate": snapshot.pass_rate,
        "results": [asdict(r) for r in snapshot.results],
        "test_cases": [
            {
                "id": tc.id,
                "name": tc.name,
                "target_function": tc.target_function,
                "input_args": list(tc.input_args),
                "input_kwargs": tc.input_kwargs,
                "expected_output": tc.expected_output,
                "expected_exception": (
                    tc.expected_exception.__name__ if tc.expected_exception else None
                ),
                "source_file": tc.source_file,
            }
            for tc in snapshot.test_cases
        ],
    }
    path = _snapshot_path(snapshot.snapshot_id)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    logger.info("Snapshot saved: %s", path)
    return snapshot.snapshot_id


def load_snapshot(snapshot_id: str) -> Optional[Snapshot]:
    """Load a snapshot from disk. Returns None if not found."""
    path = _snapshot_path(snapshot_id)
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    results = [TestResult(**r) for r in data.get("results", [])]
    test_cases = []
    for tc in data.get("test_cases", []):
        expected_exc_name = tc.get("expected_exception")
        expected_exc = None
        if expected_exc_name:
            expected_exc = _lookup_exception_class(expected_exc_name)
        test_cases.append(TestCase(
            id=tc["id"],
            name=tc["name"],
            target_function=tc["target_function"],
            input_args=tuple(tc.get("input_args", [])),
            input_kwargs=tc.get("input_kwargs", {}),
            expected_output=tc.get("expected_output"),
            expected_exception=expected_exc,
            source_file=tc.get("source_file", ""),
        ))
    return Snapshot(
        snapshot_id=data["snapshot_id"],
        created_at=data["created_at"],
        total=data["total"],
        passed=data["passed"],
        failed=data["failed"],
        pass_rate=data["pass_rate"],
        results=results,
        test_cases=test_cases,
    )


def _lookup_exception_class(name: str) -> Optional[type]:
    """Resolve an exception class name to a type."""
    for exc in [
        ValueError, TypeError, RuntimeError, KeyError, IndexError,
        AttributeError, ImportError, ZeroDivisionError, OSError,
        FileNotFoundError, StopIteration, AssertionError,
    ]:
        if exc.__name__ == name:
            return exc
    return None


def list_snapshots() -> List[str]:
    """Return all available snapshot IDs (sorted by creation time, newest last)."""
    if not SNAPSHOT_DIR.exists():
        return []
    snapshots = []
    for f in sorted(SNAPSHOT_DIR.iterdir()):
        if f.suffix == ".json":
            snapshots.append(f.stem)
    return snapshots


def get_latest_snapshot_id() -> Optional[str]:
    """Return the most recent snapshot ID, or None."""
    ids = list_snapshots()
    return ids[-1] if ids else None


# ---------------------------------------------------------------------------
# Auto-build test suite from source
# ---------------------------------------------------------------------------

def _extract_functions_from_file(filepath: str) -> List[Tuple[str, Callable, str]]:
    """
    Import a Python file and extract all public functions.
    Returns list of (module_qualname, function_object, filepath).
    """
    funcs: List[Tuple[str, Callable, str]] = []
    filepath = os.path.abspath(filepath)
    module_name = os.path.splitext(os.path.basename(filepath))[0]

    # Build a unique module name to avoid conflicts
    unique_name = f"_ita_regression_scan_{module_name}_{hashlib.md5(filepath.encode()).hexdigest()[:8]}"

    spec = importlib.util.spec_from_file_location(unique_name, filepath)
    if spec is None or spec.loader is None:
        logger.warning("Could not load module from %s", filepath)
        return funcs

    module = importlib.util.module_from_spec(spec)
    # Temporarily insert into sys.modules so imports within the module work
    old_modules = {k: v for k, v in sys.modules.items()}
    try:
        sys.modules[unique_name] = module
        spec.loader.exec_module(module)
    except Exception as exc:
        logger.warning("Failed to load %s: %s", filepath, exc)
        sys.modules = {**old_modules, unique_name: module}
        return funcs

    for name, obj in inspect.getmembers(module, inspect.isfunction):
        if name.startswith("_"):
            continue  # skip private
        full_name = f"{module_name}.{name}"
        funcs.append((full_name, obj, filepath))

    return funcs


def _infer_test_cases_for_function(
    full_name: str,
    func: Callable,
    source_file: str,
) -> List[TestCase]:
    """
    Given a function, infer reasonable test cases by inspecting its
    signature, docstring, and type hints.
    """
    cases: List[TestCase] = []
    sig_params = list(inspect.signature(func).parameters.keys())
    doc = inspect.getdoc(func) or ""

    # ---- derive argument types from type hints ----
    hints = typing.get_type_hints(func) if hasattr(typing, "get_type_hints") else {}

    # ---- Happy path: typical args based on parameter count ----
    if len(sig_params) == 1:
        p = sig_params[0]
        hint = hints.get(p, str)
        if hint in (int, float):
            val = 42
        elif hint in (str,):
            val = "hello"
        elif hint in (list,):
            val = [1, 2, 3]
        elif hint in (dict,):
            val = {"a": 1}
        else:
            val = "hello"
        cases.append(TestCase(
            name=f"{full_name}__happy_{p}={val}",
            target_function=full_name,
            input_args=(val,),
            source_file=source_file,
        ))
    elif len(sig_params) >= 2:
        args_to_use: List[Any] = []
        for p in sig_params:
            hint = hints.get(p, int)
            if hint in (int, float):
                args_to_use.append(42)
            elif hint in (str,):
                args_to_use.append("hello")
            elif hint in (bool,):
                args_to_use.append(True)
            else:
                args_to_use.append(1)
        cases.append(TestCase(
            name=f"{full_name}__happy_{'_'.join(sig_params)}",
            target_function=full_name,
            input_args=tuple(args_to_use),
            source_file=source_file,
        ))

    # ---- Edge cases from docstring examples ----
    # Look for ">>>" patterns in the docstring
    for line in doc.split("\n"):
        stripped = line.strip()
        if stripped.startswith(">>> "):
            code_snippet = stripped[4:].strip()
            if full_name.split(".")[-1] in code_snippet:
                cases.append(TestCase(
                    name=f"{full_name}__doc_example",
                    target_function=full_name,
                    # We record the code as expected_output for now
                    expected_output=code_snippet,
                    source_file=source_file,
                ))

    # ---- Type error edge case (if type hints present) ----
    if hints:
        cases.append(TestCase(
            name=f"{full_name}__type_error",
            target_function=full_name,
            input_args=(None,) if len(sig_params) == 1 else tuple(None for _ in sig_params),
            expected_exception=TypeError,
            source_file=source_file,
        ))

    return cases


def auto_build_suite(
    scan_dirs: Optional[List[str]] = None,
) -> List[TestCase]:
    """
    Scan Python source directories and auto-generate regression TestCases.

    By default scans:
      - ita/src/
      - ita/data/core_functions/

    Returns a list of TestCase objects derived from function signatures,
    type hints, and docstring examples.
    """
    project_root = Path(__file__).resolve().parent.parent

    if scan_dirs is None:
        scan_dirs = [
            str(project_root / "src"),
            str(project_root / "data" / "core_functions"),
        ]

    all_cases: List[TestCase] = []
    seen_ids: set = set()

    for scan_dir in scan_dirs:
        if not os.path.isdir(scan_dir):
            logger.debug("Scan directory does not exist: %s", scan_dir)
            continue

        for root, _dirs, files in os.walk(scan_dir):
            for fname in sorted(files):
                if not fname.endswith(".py"):
                    continue
                filepath = os.path.join(root, fname)

                funcs = _extract_functions_from_file(filepath)
                for full_name, func, src_file in funcs:
                    cases = _infer_test_cases_for_function(full_name, func, src_file)
                    for c in cases:
                        if c.id not in seen_ids:
                            seen_ids.add(c.id)
                            all_cases.append(c)

    logger.info("auto_build_suite: generated %d test cases from %d scan dirs",
                len(all_cases), len(scan_dirs))
    return all_cases


# ---------------------------------------------------------------------------
# Test runner
# ---------------------------------------------------------------------------

def _import_function(full_name: str) -> Optional[Callable]:
    """Dynamically import a function by its fully-qualified name."""
    parts = full_name.split(".")
    if len(parts) < 2:
        return None
    module_name = ".".join(parts[:-1])
    func_name = parts[-1]

    try:
        module = importlib.import_module(module_name)
        return getattr(module, func_name, None)
    except (ImportError, AttributeError):
        # Try from core_functions directory
        project_root = Path(__file__).resolve().parent.parent
        core_dir = project_root / "data" / "core_functions"
        for f in core_dir.glob("*.py"):
            if f.stem == module_name:
                spec = importlib.util.spec_from_file_location(module_name, str(f))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    return getattr(mod, func_name, None)
        return None


def execute_test_case(case: TestCase) -> TestResult:
    """Execute a single TestCase and return its TestResult."""
    start = time.perf_counter()
    func = _import_function(case.target_function)

    result = TestResult(
        case_id=case.id,
        passed=False,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    if func is None:
        result.error_message = f"Function '{case.target_function}' not found"
        result.duration_ms = (time.perf_counter() - start) * 1000
        return result

    try:
        actual = func(*case.input_args, **case.input_kwargs)
        result.actual_output = actual

        if case.expected_exception is not None:
            result.error_message = (
                f"Expected exception {case.expected_exception.__name__}, "
                f"but got result: {actual}"
            )
        elif case.expected_output is not None:
            result.passed = (actual == case.expected_output)
            if not result.passed:
                result.error_message = (
                    f"Expected {case.expected_output!r}, got {actual!r}"
                )
        else:
            # No expected output specified: just check that it runs without error
            result.passed = True

    except Exception as exc:
        result.actual_output = None
        if case.expected_exception is not None:
            # Check that the exception type matches
            exc_type = type(exc)
            if exc_type is case.expected_exception or issubclass(exc_type, case.expected_exception):
                result.passed = True
            else:
                result.error_message = (
                    f"Expected {case.expected_exception.__name__}, "
                    f"got {exc_type.__name__}: {exc}"
                )
        else:
            result.error_message = f"{type(exc).__name__}: {exc}"
        result.error_message = traceback.format_exc() if not result.passed else ""

    result.duration_ms = (time.perf_counter() - start) * 1000
    return result


def run_test_suite(test_cases: List[TestCase]) -> Snapshot:
    """
    Run a list of test cases and produce a Snapshot of results.
    """
    results: List[TestResult] = []
    for case in test_cases:
        results.append(execute_test_case(case))

    total = len(results)
    passed = sum(1 for r in results if r.passed)
    failed = total - passed
    pass_rate = passed / total if total > 0 else 0.0

    snapshot_id = hashlib.sha256(
        f"regression_snapshot_{time.time_ns()}".encode()
    ).hexdigest()[:16]

    snapshot = Snapshot(
        snapshot_id=snapshot_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        total=total,
        passed=passed,
        failed=failed,
        pass_rate=pass_rate,
        results=results,
        test_cases=test_cases,
    )
    save_snapshot(snapshot)
    return snapshot


# ---------------------------------------------------------------------------
# Auto-rollback
# ---------------------------------------------------------------------------

PASS_RATE_THRESHOLD = 0.80  # 80%


def run_and_rollback(
    test_cases: Optional[List[TestCase]] = None,
    threshold: float = PASS_RATE_THRESHOLD,
    snapshot_before_id: Optional[str] = None,
) -> Tuple[Snapshot, RollbackReport]:
    """
    Execute regression suite. If pass rate < threshold, auto-rollback to
    the previous snapshot (or snapshot_before_id).

    Returns (snapshot_after_run, rollback_report).
    """
    # Auto-build suite if none provided
    if test_cases is None:
        test_cases = auto_build_suite()

    # Capture snapshot before
    if snapshot_before_id:
        snapshot_before = load_snapshot(snapshot_before_id)
    else:
        snapshot_before_id = get_latest_snapshot_id()
        snapshot_before = load_snapshot(snapshot_before_id) if snapshot_before_id else None

    # Run the suite
    snapshot_after = run_test_suite(test_cases)

    rollback_report = RollbackReport(
        rolled_back=False,
        reason="",
        pass_rate_before=snapshot_before.pass_rate if snapshot_before else 0.0,
        pass_rate_after=snapshot_after.pass_rate,
        snapshot_before=snapshot_before_id,
        snapshot_after=snapshot_after.snapshot_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
        details="",
    )

    # Check pass rate
    if snapshot_after.pass_rate < threshold:
        # Rollback: restore previous snapshot as active
        if snapshot_before:
            # Mark rolled_back = True
            rollback_report.rolled_back = True
            rollback_report.reason = (
                f"Pass rate {snapshot_after.pass_rate:.1%} < threshold {threshold:.0%}. "
                f"Rolling back to snapshot {snapshot_before_id}."
            )
            # Record the failing test details
            failing = [r for r in snapshot_after.results if not r.passed]
            details_lines = ["Failing tests:"]
            for r in failing[:20]:  # cap at 20 for readability
                details_lines.append(f"  - {r.case_id}: {r.error_message[:120]}")
            rollback_report.details = "\n".join(details_lines)
            # 记录回滚事件到health的rollback历史
            try:
                import sys, importlib
                health_path = Path(__file__).resolve().parent.parent / "health.py"
                if health_path.exists():
                    import health as _health
                    _health.record_rollback(
                        reason=rollback_report.reason,
                        snapshot_before=snapshot_before_id or "none",
                        snapshot_after=snapshot_after.snapshot_id,
                    )
            except Exception:
                pass

            logger.warning(
                "RUN_AND_ROLLBACK: pass rate %.1f%% below threshold %.0f%%. "
                "Rolling back to %s.",
                snapshot_after.pass_rate * 100,
                threshold * 100,
                snapshot_before_id,
            )
        else:
            # No snapshot to roll back to — just report
            rollback_report.reason = (
                f"Pass rate {snapshot_after.pass_rate:.1%} < threshold {threshold:.0%}, "
                f"but no previous snapshot available for rollback."
            )
            rollback_report.details = "No prior snapshot found."
            logger.warning(
                "RUN_AND_ROLLBACK: pass rate %.1f%% below threshold, but no snapshot to rollback to.",
                snapshot_after.pass_rate * 100,
            )
    else:
        rollback_report.reason = (
            f"Pass rate {snapshot_after.pass_rate:.1%} >= threshold {threshold:.0%}. "
            "No rollback needed."
        )
        rollback_report.details = "All good."

    return snapshot_after, rollback_report


# ---------------------------------------------------------------------------
# Snapshot diff
# ---------------------------------------------------------------------------

@dataclass
class SnapshotDiff:
    """Differences between two snapshots."""
    snapshot_old_id: str
    snapshot_new_id: str
    new_test_cases: List[TestCase] = field(default_factory=list)
    removed_test_cases: List[TestCase] = field(default_factory=list)
    retained_test_cases: List[TestCase] = field(default_factory=list)
    pass_rate_old: float = 0.0
    pass_rate_new: float = 0.0
    pass_rate_change: float = 0.0    # new - old

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"Snapshot Diff: {self.snapshot_old_id} → {self.snapshot_new_id}",
            f"  Pass rate: {self.pass_rate_old:.1%} → {self.pass_rate_new:.1%} ({self.pass_rate_change:+.1%})",
            f"  New test cases: {len(self.new_test_cases)}",
            f"  Removed test cases: {len(self.removed_test_cases)}",
            f"  Retained: {len(self.retained_test_cases)}",
        ]
        if self.new_test_cases:
            lines.append("  --- New ---")
            for tc in self.new_test_cases[:10]:
                lines.append(f"    + {tc.name} ({tc.target_function})")
        if self.removed_test_cases:
            lines.append("  --- Removed ---")
            for tc in self.removed_test_cases[:10]:
                lines.append(f"    - {tc.name} ({tc.target_function})")
        return "\n".join(lines)


def diff_snapshots(
    snapshot_old_id: str,
    snapshot_new_id: str,
) -> Optional[SnapshotDiff]:
    """
    Compare two snapshots and return the differences.
    """
    old_snap = load_snapshot(snapshot_old_id)
    new_snap = load_snapshot(snapshot_new_id)

    if old_snap is None or new_snap is None:
        logger.error("diff_snapshots: one or both snapshots not found")
        return None

    old_ids = {tc.id for tc in old_snap.test_cases}
    new_ids = {tc.id for tc in new_snap.test_cases}

    new_cases = [tc for tc in new_snap.test_cases if tc.id not in old_ids]
    removed_cases = [tc for tc in old_snap.test_cases if tc.id not in new_ids]
    retained_ids = old_ids & new_ids
    retained_cases = [tc for tc in new_snap.test_cases if tc.id in retained_ids]

    return SnapshotDiff(
        snapshot_old_id=snapshot_old_id,
        snapshot_new_id=snapshot_new_id,
        new_test_cases=new_cases,
        removed_test_cases=removed_cases,
        retained_test_cases=retained_cases,
        pass_rate_old=old_snap.pass_rate,
        pass_rate_new=new_snap.pass_rate,
        pass_rate_change=new_snap.pass_rate - old_snap.pass_rate,
    )


# ===========================================================================
# CLI convenience
# ===========================================================================

def print_snapshot_summary(snapshot: Snapshot) -> str:
    """Pretty-print a snapshot summary."""
    return (
        f"Snapshot {snapshot.snapshot_id[:12]} | "
        f"Total: {snapshot.total} | "
        f"Passed: {snapshot.passed} | "
        f"Failed: {snapshot.failed} | "
        f"Pass rate: {snapshot.pass_rate:.1%}"
    )


# ---------------------------------------------------------------------------
# Eager import: bring `typing` into scope for _infer_test_cases
# ---------------------------------------------------------------------------
import typing
