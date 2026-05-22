"""
ITA Health Checker
==================
Monitors system health, including regression test pass rate,
last rollback time, and coupling complexity metrics.

Coupling Complexity (HL paper):
  Measures how many states/rules/tests/feedback/history dimensions
  a single change must consider. Higher values = higher change risk.
"""

import ast
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# 从regression模块导入共享的snapshot目录路径
try:
    from src.regression import SNAPSHOT_DIR as REGRESSION_SNAPSHOT_DIR
except ImportError:
    REGRESSION_SNAPSHOT_DIR = Path(__file__).resolve().parent / "data" / "regression_snapshots"

# ---------------------------------------------------------------------------
# Coupling Complexity — weights
# ---------------------------------------------------------------------------
# C = w1*module_coupling + w2*change_impact + w3*(1-test_coverage) + w4*rollback_rate
# 0 <= C <= 1, higher = more dangerous
W_MODULE_COUPLING = 0.3
W_CHANGE_IMPACT = 0.3
W_TEST_GAP = 0.2       # applied to (1 - test_coverage)
W_ROLLBACK_RATE = 0.2

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------
THRESHOLD_CRITICAL = 0.7   # 🔴
THRESHOLD_WARNING = 0.5    # 🟡
THRESHOLD_HEALTHY = 0.3    # 🟢


# ===================================================================
# Existing helpers (snapshot / regression / rollback)
# ===================================================================

def _load_snapshot_data(snapshot_id: str) -> Optional[Dict[str, Any]]:
    """Load raw snapshot JSON data."""
    path = REGRESSION_SNAPSHOT_DIR / f"{snapshot_id}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def get_latest_snapshot_id() -> Optional[str]:
    """Return the most recent snapshot ID.（委派至regression模块）"""
    try:
        from src.regression import get_latest_snapshot_id as _reg_get_latest
        return _reg_get_latest()
    except ImportError:
        return None


def check_regression_pass_rate() -> Dict[str, Any]:
    """
    Check the latest regression snapshot pass rate.
    Returns a dict with status and details.
    """
    latest_id = get_latest_snapshot_id()
    if latest_id is None:
        return {
            "status": "no_data",
            "pass_rate": None,
            "message": "No regression snapshots found",
        }

    data = _load_snapshot_data(latest_id)
    if data is None:
        return {
            "status": "error",
            "pass_rate": None,
            "message": f"Could not load snapshot {latest_id}",
        }

    pass_rate = data.get("pass_rate", 0.0)
    total = data.get("total", 0)
    passed = data.get("passed", 0)
    failed = data.get("failed", 0)
    created_at = data.get("created_at", "unknown")

    if pass_rate >= 0.80:
        status = "healthy"
    elif pass_rate >= 0.50:
        status = "degraded"
    else:
        status = "critical"

    return {
        "status": status,
        "pass_rate": pass_rate,
        "total_tests": total,
        "passed": passed,
        "failed": failed,
        "snapshot_id": latest_id,
        "snapshot_created": created_at,
        "message": (
            f"Regression pass rate: {pass_rate:.1%} "
            f"({passed}/{total}) — {status}"
        ),
    }


def check_last_rollback() -> Dict[str, Any]:
    """
    Check the most recent rollback event by scanning snapshots
    for rollback marker files or inferring from pass rate drops.
    """
    rollback_log = REGRESSION_SNAPSHOT_DIR / "rollback_history.json"
    if rollback_log.exists():
        with open(rollback_log) as f:
            history = json.load(f)
        if history:
            last = history[-1]
            return {
                "status": "rollback_occurred",
                "last_rollback_time": last.get("timestamp", "unknown"),
                "last_rollback_reason": last.get("reason", ""),
                "rollback_count": len(history),
            }

    return {
        "status": "no_rollback",
        "last_rollback_time": None,
        "message": "No rollback events recorded",
    }


def record_rollback(reason: str, snapshot_before: str = "", snapshot_after: str = ""):
    """
    Record a rollback event in the rollback history log.
    """
    rollback_log = REGRESSION_SNAPSHOT_DIR / "rollback_history.json"
    REGRESSION_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
        "snapshot_before": snapshot_before,
        "snapshot_after": snapshot_after,
    }

    history: List[Dict] = []
    if rollback_log.exists():
        with open(rollback_log) as f:
            try:
                history = json.load(f)
            except (json.JSONDecodeError, Exception):
                history = []

    history.append(entry)
    with open(rollback_log, "w") as f:
        json.dump(history, f, indent=2)

    logger.info("Rollback recorded: %s", reason)


# ===================================================================
# Coupling Complexity — Metric 1: Module Coupling
# ===================================================================

# Directories to scan for module coupling analysis
COUPLING_SCAN_DIRS = [
    "src",
    "data/core_functions",
]


def _resolve_project_root() -> Path:
    """Resolve the ITA project root (parent of ita/health.py)."""
    return Path(__file__).resolve().parent


def _python_files_in(path: Path) -> List[Path]:
    """Recursively collect all .py files under a directory."""
    if not path.is_dir():
        return []
    return sorted(path.rglob("*.py"))


# Known Python standard library module names (top-level packages)
_STDLIB_MODULES: Set[str] = {
    "abc", "aifc", "argparse", "array", "ast", "asynchat", "asyncio",
    "asyncore", "atexit", "audioop", "base64", "bdb", "binascii",
    "binhex", "bisect", "builtins", "bz2", "calendar", "cgi", "cgitb",
    "chunk", "cmath", "cmd", "code", "codecs", "codeop", "collections",
    "colorsys", "compileall", "concurrent", "configparser", "contextlib",
    "contextvars", "copy", "copyreg", "cProfile", "crypt", "csv", "ctypes",
    "curses", "dataclasses", "datetime", "dbm", "decimal", "difflib",
    "dis", "distutils", "doctest", "email", "encodings", "enum", "errno",
    "faulthandler", "fcntl", "filecmp", "fileinput", "fnmatch", "fractions",
    "ftplib", "functools", "gc", "getopt", "getpass", "gettext", "glob",
    "graphlib", "grp", "gzip", "hashlib", "heapq", "hmac", "html", "http",
    "idlelib", "imaplib", "imghdr", "imp", "importlib", "inspect", "io",
    "ipaddress", "itertools", "json", "keyword", "lib2to3", "linecache",
    "locale", "logging", "lzma", "mailbox", "mailcap", "marshal", "math",
    "mimetypes", "mmap", "modulefinder", "multiprocessing", "netrc", "nis",
    "nntplib", "numbers", "operator", "optparse", "os", "ossaudiodev",
    "pathlib", "pdb", "pickle", "pickletools", "pipes", "pkgutil",
    "platform", "plistlib", "poplib", "posix", "posixpath", "pprint",
    "profile", "pstats", "pty", "pwd", "py_compile", "pyclbr",
    "pydoc", "queue", "quopri", "random", "re", "readline", "reprlib",
    "resource", "rlcompleter", "runpy", "sched", "secrets", "select",
    "selectors", "shelve", "shlex", "shutil", "signal", "site", "smtpd",
    "smtplib", "sndhdr", "socket", "socketserver", "sqlite3", "ssl",
    "stat", "statistics", "string", "stringprep", "struct", "subprocess",
    "sunau", "symtable", "sys", "sysconfig", "syslog", "tabnanny",
    "tarfile", "telnetlib", "tempfile", "termios", "test", "textwrap",
    "threading", "time", "timeit", "tkinter", "token", "tokenize",
    "tomllib", "trace", "traceback", "tracemalloc", "tty", "turtle",
    "turtledemo", "types", "typing", "unicodedata", "unittest", "urllib",
    "uu", "uuid", "venv", "warnings", "wave", "weakref", "webbrowser",
    "winreg", "winsound", "wsgiref", "xdrlib", "xml", "xmlrpc",
    "zipapp", "zipfile", "zipimport", "zlib", "zoneinfo",
}


def _is_stdlib_module(name: str) -> bool:
    """Check if a top-level module name is part of the Python standard library."""
    return name in _STDLIB_MODULES


def _parse_imports(filepath: Path) -> Tuple[Set[str], Set[str]]:
    """
    Parse a Python file and return (stdlib_modules, local_modules) used.
    Local modules are those in the ITA project (not stdlib).
    """
    stdlib = set()
    local = set()
    try:
        tree = ast.parse(filepath.read_text(), filename=str(filepath))
    except SyntaxError:
        return stdlib, local

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name.split(".")[0]
                if _is_stdlib_module(name):
                    stdlib.add(name)
                else:
                    local.add(name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            # Relative imports (starting with '.') point to local modules
            if module.startswith("."):
                local.add("ita")
            else:
                base = module.split(".")[0]
                if base:
                    if _is_stdlib_module(base):
                        stdlib.add(base)
                    else:
                        local.add(base)
    return stdlib, local


def module_coupling() -> Dict[str, Any]:
    """
    Metric 1: Count how many other modules each module directly depends on.
    
    For each .py file in the scan directories, parse AST to find import statements
    pointing to other local modules. The coupling score for a file is the number
    of distinct local modules it imports.

    Returns:
        {
            "files": { <filepath>: {"local_deps": [str], "dep_count": int}, ... },
            "max_coupling": float,   # max dep count observed
            "avg_coupling": float,
            "score": float           # normalized to 0..1 (avg / max, capped at 1)
        }
    """
    project_root = _resolve_project_root()
    all_files: List[Path] = []
    for rel_dir in COUPLING_SCAN_DIRS:
        scan_path = project_root / rel_dir
        all_files.extend(_python_files_in(scan_path))

    file_coupling: Dict[str, Dict[str, Any]] = {}
    for fp in all_files:
        _, local_deps = _parse_imports(fp)
        dep_list = sorted(local_deps) if local_deps else []
        file_coupling[str(fp.relative_to(project_root))] = {
            "local_deps": dep_list,
            "dep_count": len(dep_list),
        }

    dep_counts = [v["dep_count"] for v in file_coupling.values()]
    max_coupling = max(dep_counts) if dep_counts else 0
    avg_coupling = sum(dep_counts) / len(dep_counts) if dep_counts else 0.0

    # Score: normalized between 0..1 (how close avg coupling is to max)
    score = min(avg_coupling / max_coupling, 1.0) if max_coupling > 0 else 0.0

    # Also produce a per-module normalized score
    for info in file_coupling.values():
        info["normalized"] = min(info["dep_count"] / max_coupling, 1.0) if max_coupling > 0 else 0.0

    return {
        "files": file_coupling,
        "max_coupling": max_coupling,
        "avg_coupling": round(avg_coupling, 4),
        "score": round(score, 4),
        "description": "Average number of other modules each module depends on (normalized 0..1)",
        "unit": "ratio",
    }


# ===================================================================
# Coupling Complexity — Metric 2: Change Impact
# ===================================================================

def change_impact() -> Dict[str, Any]:
    """
    Metric 2: How many regression tests a single change would trigger.
    
    Counts total test cases in the latest snapshot (est_test_count).
    If no snapshot exists, falls back to scanning test_regression.py
    or counts auto-generated test cases.

    Returns:
        {
            "est_test_count": int,
            "score": float,       # normalized 0..1 using log scale
            "description": str
        }
    """
    latest_id = get_latest_snapshot_id()
    if latest_id:
        data = _load_snapshot_data(latest_id)
        if data:
            total = data.get("total", 0)
            # Use a soft cap: impact_score = min(total / 100, 1.0)
            score = min(total / 100.0, 1.0)
            return {
                "est_test_count": total,
                "score": round(score, 4),
                "snapshot_id": latest_id,
                "description": f"Estimated test count from snapshot: {total} tests",
                "unit": "count (normalized with cap at 100)",
            }

    # Fallback: scan test_regression.py for test function count
    test_file = _resolve_project_root() / "tests" / "test_regression.py"
    test_count = 0
    if test_file.exists():
        try:
            tree = ast.parse(test_file.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                    test_count += 1
        except SyntaxError:
            pass

    score = min(test_count / 100.0, 1.0)
    return {
        "est_test_count": test_count,
        "score": round(score, 4),
        "description": f"Estimated test count from test file scanning: {test_count} tests",
        "unit": "count (normalized with cap at 100)",
    }


# ===================================================================
# Coupling Complexity — Metric 3: Test Coverage
# ===================================================================

def _collect_module_functions(scan_dirs: Optional[List[str]] = None) -> Dict[str, List[str]]:
    """
    Scan Python source files and extract all public function names
    (not starting with '_'), grouped by module.
    """
    project_root = _resolve_project_root()
    if scan_dirs is None:
        scan_dirs = COUPLING_SCAN_DIRS

    module_funcs: Dict[str, List[str]] = {}
    for rel_dir in scan_dirs:
        scan_path = project_root / rel_dir
        for fp in _python_files_in(scan_path):
            rel = str(fp.relative_to(project_root))
            try:
                tree = ast.parse(fp.read_text())
            except SyntaxError:
                continue
            funcs = []
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                    funcs.append(node.name)
            if funcs:
                module_funcs[rel] = funcs
    return module_funcs


def _collect_regression_targets() -> Set[str]:
    """
    Collect all function names that have regression test cases.
    Reads from the latest snapshot's test_cases, or fallback to
    scanning test_regression.py for target_function references.
    """
    targets: Set[str] = set()

    # First try from latest snapshot
    latest_id = get_latest_snapshot_id()
    if latest_id:
        data = _load_snapshot_data(latest_id)
        if data:
            for tc in data.get("test_cases", []):
                func = tc.get("target_function", "")
                if func:
                    # Extract function name from module.func notation
                    parts = func.split(".")
                    if len(parts) >= 2:
                        targets.add(parts[-1])  # function name only
    
    # If snapshot has no data, scan test file
    if not targets:
        test_file = _resolve_project_root() / "tests" / "test_regression.py"
        if test_file.exists():
            try:
                tree = ast.parse(test_file.read_text())
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call):
                        # Look for TestCase(...) constructor calls
                        if isinstance(node.func, ast.Name) and node.func.id == "TestCase":
                            for kw in node.keywords:
                                if kw.arg == "target_function" and isinstance(kw.value, ast.Constant):
                                    func = kw.value.value
                                    parts = func.split(".")
                                    if len(parts) >= 2:
                                        targets.add(parts[-1])
            except SyntaxError:
                pass

    return targets


def test_coverage() -> Dict[str, Any]:
    """
    Metric 3: What proportion of functions/modules have tests?
    
    Coverage = covered_functions / total_functions (across scan directories).
    Uses snapshot test case target_functions as "covered" set.

    Returns:
        {
            "total_functions": int,
            "covered_functions": int,
            "coverage": float,       # 0..1
            "score": float,          # same as coverage
            "uncovered_modules": [str],
            "description": str
        }
    """
    module_funcs = _collect_module_functions()
    covered_targets = _collect_regression_targets()

    total_functions = 0
    covered_functions = 0
    uncovered_modules: List[str] = []

    for mod_path, funcs in module_funcs.items():
        for fn in funcs:
            total_functions += 1
            if fn in covered_targets:
                covered_functions += 1
        # Check if module has any uncovered functions
        mod_covered = any(fn in covered_targets for fn in funcs)
        if not mod_covered:
            uncovered_modules.append(mod_path)

    coverage = covered_functions / total_functions if total_functions > 0 else 0.0

    return {
        "total_functions": total_functions,
        "covered_functions": covered_functions,
        "coverage": round(coverage, 4),
        "score": round(coverage, 4),
        "uncovered_modules": uncovered_modules,
        "description": f"Test coverage: {covered_functions}/{total_functions} functions have tests",
        "unit": "ratio",
    }


# ===================================================================
# Coupling Complexity — Metric 4: Rollback Rate
# ===================================================================

def rollback_rate(window_days: int = 30) -> Dict[str, Any]:
    """
    Metric 4: What fraction of recent changes resulted in rollback?
    
    Reads rollback_history.json and calculates:
        rate = rollbacks / (rollbacks + successful_deployments)
    
    Since we may not track successful deployments explicitly, we estimate
    from snapshot count: each snapshot = one deployment attempt.
    Rollbacks are the subset of those that triggered a rollback event.

    Args:
        window_days: Look back window for counting events (default 30)

    Returns:
        {
            "rollbacks": int,
            "attempts": int,
            "rate": float,           # 0..1
            "score": float,          # same as rate
            "description": str
        }
    """
    # Count rollback events in the window
    rollback_log = REGRESSION_SNAPSHOT_DIR / "rollback_history.json"
    rollbacks_in_window = 0
    total_rollbacks = 0
    if rollback_log.exists():
        try:
            with open(rollback_log) as f:
                history = json.load(f)
            total_rollbacks = len(history)
            cutoff = datetime.now(timezone.utc).timestamp() - (window_days * 86400)
            for entry in history:
                ts = entry.get("timestamp", "")
                try:
                    dt = datetime.fromisoformat(ts)
                    if dt.timestamp() >= cutoff:
                        rollbacks_in_window += 1
                except (ValueError, TypeError):
                    pass
        except (json.JSONDecodeError, Exception):
            pass

    # Count total snapshot attempts
    snapshot_count = 0
    if REGRESSION_SNAPSHOT_DIR.exists():
        snapshot_count = len(list(REGRESSION_SNAPSHOT_DIR.glob("*.json")))
        # Exclude the rollback_history.json itself
        snapshot_count -= 1 if (REGRESSION_SNAPSHOT_DIR / "rollback_history.json").exists() else 0

    # Estimate attempts: each snapshot is an attempt; rollbacks are subset
    attempts = snapshot_count
    rate = rollbacks_in_window / attempts if attempts > 0 else 0.0

    return {
        "rollbacks": rollbacks_in_window,
        "attempts": attempts,
        "rate": round(rate, 4),
        "score": round(rate, 4),
        "window_days": window_days,
        "description": f"Rollback rate: {rollbacks_in_window}/{attempts} recent deployments rolled back",
        "unit": "ratio",
    }


# ===================================================================
# Composite Coupling Complexity Score
# ===================================================================
# C = w1*module_coupling + w2*change_impact + w3*(1-test_coverage) + w4*rollback_rate
# 0 ≤ C ≤ 1,  higher = more dangerous

def compute_coupling_complexity() -> Dict[str, Any]:
    """
    Compute all four coupling complexity metrics and the composite score.
    
    Returns:
        {
            "score": float,          # composite C (0..1)
            "level": str,            # "🔴 警告" | "🟡 关注" | "🟢 健康"
            "metrics": { ... },
            "weights": { ... },
            "description": str
        }
    """
    mc = module_coupling()
    ci = change_impact()
    tc = test_coverage()
    rr = rollback_rate()

    # Individual metric scores (all 0..1, higher = more dangerous for coupling)
    score_module_coupling = mc["score"]       # 0..1, higher = more inter-module deps
    score_change_impact = ci["score"]         # 0..1, higher = more tests triggered
    score_test_gap = 1.0 - tc["score"]        # 0..1, higher = less coverage
    score_rollback_rate = rr["score"]         # 0..1, higher = more rollbacks

    composite = (
        W_MODULE_COUPLING * score_module_coupling
        + W_CHANGE_IMPACT * score_change_impact
        + W_TEST_GAP * score_test_gap
        + W_ROLLBACK_RATE * score_rollback_rate
    )
    composite = round(composite, 4)

    # Determine level
    if composite > THRESHOLD_CRITICAL:
        level = "🔴 警告"
    elif composite > THRESHOLD_WARNING:
        level = "🟡 关注"
    else:
        level = "🟢 健康"

    return {
        "score": composite,
        "level": level,
        "metrics": {
            "module_coupling": {
                "score": score_module_coupling,
                "detail": mc,
            },
            "change_impact": {
                "score": score_change_impact,
                "detail": ci,
            },
            "test_coverage": {
                "score": tc["score"],
                "gap": score_test_gap,
                "detail": tc,
            },
            "rollback_rate": {
                "score": score_rollback_rate,
                "detail": rr,
            },
        },
        "weights": {
            "module_coupling": W_MODULE_COUPLING,
            "change_impact": W_CHANGE_IMPACT,
            "test_gap": W_TEST_GAP,
            "rollback_rate": W_ROLLBACK_RATE,
        },
        "description": (
            f"C = {W_MODULE_COUPLING}×mod_coupling + {W_CHANGE_IMPACT}×change_impact "
            f"+ {W_TEST_GAP}×(1-test_coverage) + {W_ROLLBACK_RATE}×rollback_rate "
            f"= {composite} — {level}"
        ),
    }


# ===================================================================
# Extended run_all_checks
# ===================================================================

def run_all_checks() -> Dict[str, Any]:
    """
    Run all health checks and return a comprehensive report,
    including coupling complexity analysis.
    """
    regression_check = check_regression_pass_rate()
    rollback_check = check_last_rollback()
    coupling = compute_coupling_complexity()

    all_healthy = (
        regression_check.get("status") != "critical"
        and rollback_check.get("status") != "rollback_failed"
        and coupling["score"] < THRESHOLD_CRITICAL
    )

    overall_status = "healthy" if all_healthy else "degraded"

    return {
        "status": overall_status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checks": {
            "regression_pass_rate": regression_check,
            "last_rollback": rollback_check,
            "coupling_complexity": coupling,
        },
    }


# ===================================================================
# CLI
# ===================================================================

if __name__ == "__main__":
    import pprint
    result = run_all_checks()
    pprint.pprint(result)
