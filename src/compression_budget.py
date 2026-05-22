"""
ITA Compression Budget
======================
HL-style per-iteration compression enforcement.

Each iteration *must* consume at least 1 unit of compression budget.
Code that never compresses inevitably degrades into a mess.
"""
import enum
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Compression operation types & point values
# ---------------------------------------------------------------------------

class CompressionOpType(enum.Enum):
    """Types of compression operations with their point values."""
    MERGE_FUNCTIONS = 2   # Merge duplicate/redundant functions
    SIMPLIFY_LOGIC = 1    # Simplify branching / conditional logic
    DELETE_DEAD_CODE = 1  # Remove dead / unreachable code
    REFACTOR_MODULE = 3   # Major module-level refactoring
    REDUCE_COMPLEXITY = 2 # Reduce coupling / cyclomatic complexity


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class CompressionOp:
    """A single compression operation record."""
    op_type: CompressionOpType
    description: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    points: int = 0

    def __post_init__(self):
        if self.points == 0:
            self.points = self.op_type.value

# 删除OP_WEIGHTS死代码字典


# ---------------------------------------------------------------------------
# Budget manager
# ---------------------------------------------------------------------------

@dataclass
class CompressionBudget:
    """Compression budget manager.

    Tracks total budget, consumption, and enforces per-iteration minimums.

    Usage::

        budget = CompressionBudget(total_budget=100)
        budget.consume(CompressionOpType.MERGE_FUNCTIONS, "merged two helpers")
        report = budget.report()
        result = budget.enforce(iteration=5)

    Strategy (HL paper):
        - Iteration N  =>  must have consumed >= N points (avg 1/iteration)
        - 3 iterations without compression  =>  🔴 warning
        - Total < 20% of budget             =>  🟡 hint
    """
    total_budget: int
    used_budget: int = 0
    compression_operations: List[CompressionOp] = field(default_factory=list)
    last_compression: Optional[datetime] = None
    last_check_iteration: int = 0  # 上一次enforce检查时的迭代号

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def consume(
        self,
        op_type: CompressionOpType,
        description: str = "",
        timestamp: Optional[datetime] = None,
    ) -> CompressionOp:
        """Record a compression operation and consume budget points."""
        points = op_type.value
        op = CompressionOp(
            op_type=op_type,
            description=description,
            timestamp=timestamp or datetime.now(timezone.utc),
            points=points,
        )
        self.compression_operations.append(op)
        self.used_budget += points
        self.last_compression = op.timestamp
        logger.info(
            "Compression: %s (%+d pts, total used: %d/%d)",
            op_type.name, points, self.used_budget, self.total_budget,
        )
        return op

    def report(self) -> dict:
        """Return a structured status report."""
        now = datetime.now(timezone.utc)
        ratio = self.used_budget / max(self.total_budget, 1)

        # Count iterations since last compression
        if self.compression_operations:
            iterations_since_last = self._compute_iterations_since_last()
        else:
            iterations_since_last = None

        return {
            "total_budget": self.total_budget,
            "used_budget": self.used_budget,
            "remaining_budget": self.total_budget - self.used_budget,
            "usage_ratio": round(ratio, 3),
            "operations_count": len(self.compression_operations),
            "last_compression": (
                self.last_compression.isoformat() if self.last_compression else None
            ),
            "iterations_since_last_compression": iterations_since_last,
            "operations": [
                {
                    "type": op.op_type.name,
                    "points": op.points,
                    "description": op.description,
                    "timestamp": op.timestamp.isoformat(),
                }
                for op in self.compression_operations
            ],
        }

    def enforce(self, iteration: int) -> dict:
        """Enforce compression budget for a given iteration number.

        Args:
            iteration: Current iteration number (1-based).

        Returns:
            A dict with keys:
                - passed (bool): whether enforcement passes
                - status (str): one of "OK", "WARNING", "FAIL"
                - required (int): minimum points required
                - current (int): points consumed so far
                - message (str): human-readable message
                - suggestions (list[str]): recommended compression ops (if failing)
        """
        required = iteration  # N iterations => at least N points
        current = self.used_budget
        now = datetime.now(timezone.utc)

        # --- Check: total budget consumed < 20% ? ---
        ratio = current / max(self.total_budget, 1)
        low_budget_warning = ratio < 0.20

        # --- Check: 3 iterations without compression? ---
        stale_warning = self._detect_stale(iteration)

        # --- Check: per-iteration minimum ---
        if current >= required:
            # Passes the minimum
            messages = [f"✅ Compression budget OK — used {current}/{required} points."]
            status = "OK"
            if stale_warning:
                messages.append(stale_warning)
                status = "WARNING"
            if low_budget_warning:
                messages.append(
                    f"🟡 Low compression: only {current}/{self.total_budget} "
                    f"({ratio*100:.0f}%) used — aim for ≥20%."
                )
                status = "WARNING"
            return {
                "passed": True,
                "status": status,
                "required": required,
                "current": current,
                "message": " ".join(messages),
                "suggestions": [],
            }
        else:
            # Fails — suggest compression operations
            deficit = required - current
            suggestions = self._suggest_operations(deficit)
            parts = [
                f"❌ Compression budget FAIL — used {current}, need ≥{required} "
                f"(deficit: {deficit})."
            ]
            if stale_warning:
                parts.append(stale_warning)
            if low_budget_warning:
                parts.append(
                    f"🟡 Low compression: only {current}/{self.total_budget} "
                    f"({ratio*100:.0f}%) used."
                )
            parts.append(f"Suggested operations: {'; '.join(suggestions)}")
            return {
                "passed": False,
                "status": "FAIL",
                "required": required,
                "current": current,
                "message": " ".join(parts),
                "suggestions": suggestions,
            }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_iterations_since_last(self) -> int:
        """Estimate iterations since last compression using last_check_iteration."""
        if not self.compression_operations or self.last_check_iteration == 0:
            return 0
        # 用最近一次压缩操作的记录时间推断间隔
        last_op = self.compression_operations[-1]
        # 如果last_check_iteration比压缩操作次数大，差值就是间隔
        gap = max(0, self.last_check_iteration - len(self.compression_operations))
        return gap

    def _detect_stale(self, iteration: int) -> Optional[str]:
        """Return a warning string if ≥3 iterations without compression."""
        if len(self.compression_operations) == 0:
            if iteration >= 3:
                return "🔴 No compression operations ever recorded — 3+ iterations stale!"
            return None

        last_op = self.compression_operations[-1]
        # Estimate how many iterations have passed since the last op.
        # We use used_budget as a proxy for total compression effort.
        # A simpler approach: if the total used_budget hasn't grown by >=1
        # in the last 3 iterations, that's stale.
        # But we don't have iteration history. Use used_budget delta.
        # Actually: each op has known points. If the sum of all points is
        # small relative to iteration count, we're stale.
        expected_min = iteration  # at least 1 per iteration
        if self.used_budget < expected_min - 2:
            deficit_iters = expected_min - self.used_budget
            if deficit_iters >= 3:
                return (
                    f"🔴 Stale compression! ~{deficit_iters} iterations since "
                    f"last meaningful compression (used {self.used_budget}, "
                    f"expected ≥{expected_min})."
                )
        return None

    def _suggest_operations(self, deficit: int) -> List[str]:
        """Suggest compression operations to cover the deficit."""
        suggestions = []
        remaining = deficit

        # Prioritize high-value operations
        high_value = [
            (CompressionOpType.REFACTOR_MODULE, "Refactor a module to reduce coupling"),
            (CompressionOpType.MERGE_FUNCTIONS, "Merge duplicate or similar functions"),
            (CompressionOpType.REDUCE_COMPLEXITY, "Reduce cyclomatic complexity / coupling"),
        ]
        for op_type, desc in high_value:
            if remaining <= 0:
                break
            suggestions.append(f"{desc} (+{op_type.value})")
            remaining -= op_type.value

        # Fill remaining with smaller ops
        small_ops = [
            (CompressionOpType.SIMPLIFY_LOGIC, "Simplify logic branches"),
            (CompressionOpType.DELETE_DEAD_CODE, "Delete dead/unreachable code"),
        ]
        for op_type, desc in small_ops:
            while remaining > 0:
                suggestions.append(f"{desc} (+{op_type.value})")
                remaining -= op_type.value

        return suggestions


# ===================================================================
# Convenience: check_budget_enforcement
# ===================================================================

def check_budget_enforcement(
    budget: CompressionBudget,
    iteration: int,
) -> dict:
    """Check if compression budget is enforced for a given iteration.

    Wraps ``budget.enforce(iteration)`` but also logs the result
    and prints a summary.

    Returns the same dict as ``budget.enforce()``.
    """
    result = budget.enforce(iteration)
    if result["passed"]:
        logger.info("Compression enforcement passed: %s", result["message"])
    else:
        logger.warning("Compression enforcement failed: %s", result["message"])
    return result
