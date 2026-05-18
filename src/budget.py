"""
ITA Compression Budget — 压缩预算机制

HEURISTIC LEARNING 核心原则：
    "只增长不压缩，必成屎山代码。"

每次迭代必须消耗至少1单位压缩预算（compression budget）。
压缩预算 = 减少的代码行数 + 合并的模块数 + 消除的冗余 × 加权因子

本模块实现：
    1. 压缩预算追踪 — 每次迭代记录代码增减+压缩操作
    2. 预算耗尽警告 — 连续N次迭代无压缩操作时告警
    3. 债务累积 — 未履行的压缩预算累积为"压缩债务"
    4. 强制冻结 — 债务超过阈值时冻结新功能开发
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════

@dataclass
class CompressAction:
    """一次压缩操作的记录"""
    action_type: str               # merge | delete | simplify | refactor | inline
    description: str               # 操作描述
    lines_before: int              # 操作前的行数
    lines_after: int               # 操作后的行数
    lines_saved: int               # 减少的行数
    modules_affected: List[str]    # 影响的模块
    credit: float                  # 压缩积分（折合为预算单位）

    def __post_init__(self):
        self.lines_saved = max(0, self.lines_before - self.lines_after)


@dataclass
class IterationRecord:
    """一次迭代的记录"""
    iteration_id: str              # 迭代标识
    timestamp: str
    description: str               # 迭代描述
    lines_added: int = 0           # 新增代码行数
    lines_removed: int = 0         # 删除代码行数
    net_change: int = 0            # 净变化
    compress_actions: List[dict] = field(default_factory=list)  # 压缩操作
    compress_credit: float = 0.0   # 本次积分的总压缩积分
    budget_used: float = 0.0       # 本次消耗的预算
    budget_remaining: float = 0.0   # 本次后剩余预算

    def summary(self) -> str:
        """一行摘要"""
        actions = len(self.compress_actions)
        return (f"[{self.iteration_id}] {self.description}: "
                f"净增{self.net_change:+d}行, "
                f"压缩{actions}次({self.compress_credit:.1f}积分), "
                f"预算剩余{self.budget_remaining:.1f}")


@dataclass
class BudgetStatus:
    """当前预算状态"""
    total_budget: float
    used_budget: float
    remaining_budget: float
    compression_debt: float       # 累积债务
    iterations_without_compress: int  # 连续无压缩迭代次数
    frozen: bool                  # 是否已冻结
    freeze_reason: str = ""       # 冻结原因
    recommendations: List[str] = field(default_factory=list)

    def summary(self) -> str:
        status = "🟢 健康" if not self.frozen else "🔴 已冻结"
        return (f"压缩预算 [{status}]: "
                f"剩余{self.remaining_budget:.1f}/{self.total_budget:.1f}, "
                f"债务{self.compression_debt:.1f}, "
                f"连续{self.iterations_without_compress}次无压缩")


# ═══════════════════════════════════════════════
# 压缩预算管理器
# ═══════════════════════════════════════════════

class BudgetManager:
    """压缩预算管理器

    核心规则（HL对齐）：
        1. 每次迭代必须消耗至少1单位压缩预算
        2. 压缩预算 = 压缩操作积分 - 净增代码行数 × 系数
        3. 连续3次迭代无压缩 → 警告
        4. 连续5次迭代无压缩 → 冻结
        5. 累计债务 > 10 → 冻结
        6. 冻结后必须至少消耗预算的一半才能解冻

    压缩积分标准：
        | 操作 | 积分/单位 |
        |------|----------|
        | 合并模块 (merge) | 3.0 |
        | 删除死代码 (delete) | 2.0 |
        | 重构简化 (simplify) | 2.0 |
        | 内联函数 (inline) | 1.5 |
        | 重命名提高可读性 (refactor) | 1.0 |
        | 添加注释/文档 | 0.5 |

    预算消耗 = 净增行数 × 0.1 + 新模块数 × 1.0
    压缩积分 > 消耗 → 预算增加
    压缩积分 < 消耗 → 预算减少，差额转为债务
    """

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or Path("data/budget")
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # 预算状态
        self.total_budget: float = 10.0       # 初始预算
        self.used_budget: float = 0.0
        self.remaining_budget: float = 10.0
        self.compression_debt: float = 0.0
        self.iterations_without_compress: int = 0
        self.frozen: bool = False
        self.freeze_reason: str = ""

        # 历史记录
        self.history: List[IterationRecord] = []

        # 阈值配置
        self.FREEZE_DEBT_THRESHOLD = 10.0     # 债务冻结阈值
        self.FREEZE_ITER_THRESHOLD = 5        # 连续无压缩冻结阈值
        self.WARN_ITER_THRESHOLD = 3          # 连续无压缩警告阈值
        self.BUDGET_PER_LINE = 0.1            # 每行消耗的预算
        self.BUDGET_PER_NEW_MODULE = 1.0      # 每个新模块消耗的预算

        self._load_history()

    def record_iteration(self, iteration_id: str, description: str,
                         lines_added: int, lines_removed: int = 0,
                         new_modules: int = 0,
                         compress_actions: Optional[List[CompressAction]] = None
                         ) -> IterationRecord:
        """记录一次迭代并更新预算状态"""
        net_change = lines_added - lines_removed
        actions = compress_actions or []

        # 计算压缩积分
        compress_credit = sum(a.credit for a in actions)

        # 计算预算消耗
        consumption = (net_change * self.BUDGET_PER_LINE +
                       new_modules * self.BUDGET_PER_NEW_MODULE)
        consumption = max(0, consumption)  # 只计正消耗

        # 更新预算
        net_budget = compress_credit - consumption

        if net_budget >= 0:
            # 压缩足够，预算增加
            self.remaining_budget += net_budget
            self.total_budget += net_budget
            self.iterations_without_compress = 0

            # 偿还债务
            debt_paydown = min(self.compression_debt, net_budget * 0.5)
            self.compression_debt -= debt_paydown
        else:
            # 消耗大于压缩，预算减少
            shortfall = -net_budget
            if self.remaining_budget >= shortfall:
                self.remaining_budget -= shortfall
            else:
                # 预算不足，转为债务
                remaining_shortfall = shortfall - self.remaining_budget
                self.remaining_budget = 0
                self.compression_debt += remaining_shortfall

            if not actions:
                self.iterations_without_compress += 1

        self.used_budget = self.total_budget - self.remaining_budget

        # 检查冻结条件
        self._check_freeze()

        record = IterationRecord(
            iteration_id=iteration_id,
            timestamp=datetime.now().isoformat(),
            description=description,
            lines_added=lines_added,
            lines_removed=lines_removed,
            net_change=net_change,
            compress_actions=[asdict(a) for a in actions],
            compress_credit=round(compress_credit, 2),
            budget_used=round(consumption, 2),
            budget_remaining=round(self.remaining_budget, 2),
        )

        self.history.append(record)
        self._save_record(record)
        self._log_iteration(record)

        return record

    def status(self) -> BudgetStatus:
        """获取当前预算状态"""
        recs = self._recommendations()
        return BudgetStatus(
            total_budget=round(self.total_budget, 2),
            used_budget=round(self.used_budget, 2),
            remaining_budget=round(self.remaining_budget, 2),
            compression_debt=round(self.compression_debt, 2),
            iterations_without_compress=self.iterations_without_compress,
            frozen=self.frozen,
            freeze_reason=self.freeze_reason,
            recommendations=recs,
        )

    def force_compress(self, description: str,
                       lines_saved: int,
                       modules: List[str]) -> CompressAction:
        """强制压缩操作（冻结后必须调用才能解冻）"""
        action = CompressAction(
            action_type="simplify",
            description=description,
            lines_before=lines_saved * 2,  # 估算
            lines_after=lines_saved,
            lines_saved=lines_saved,
            modules_affected=modules,
            credit=lines_saved * 0.1 + 1.0,  # 每10行=1积分,保底1
        )

        # 强制压缩后检查是否能解冻
        self.remaining_budget += action.credit
        self.iterations_without_compress = 0

        # 如果剩余预算 > 冻结预算的一半，解冻
        if self.frozen and self.remaining_budget > self.total_budget * 0.3:
            self.frozen = False
            self.freeze_reason = ""

        return action

    # ── 内部方法 ──

    def _check_freeze(self):
        """检查冻结条件"""
        if self.compression_debt >= self.FREEZE_DEBT_THRESHOLD:
            self.frozen = True
            self.freeze_reason = (f"压缩债务{self.compression_debt:.1f}≥"
                                  f"冻结阈值{self.FREEZE_DEBT_THRESHOLD}")

        elif self.iterations_without_compress >= self.FREEZE_ITER_THRESHOLD:
            self.frozen = True
            self.freeze_reason = (f"连续{self.iterations_without_compress}次"
                                  f"无压缩操作（阈值{self.FREEZE_ITER_THRESHOLD}）")

    def _recommendations(self) -> List[str]:
        """生成建议"""
        recs = []

        if self.frozen:
            recs.append("🔴 项目已冻结！需执行压缩操作解冻")
            recs.append(f"   解冻条件：剩余预算 > {self.total_budget * 0.3:.1f}")
            recs.append(f"   当前剩余：{self.remaining_budget:.1f}")

        if self.compression_debt > 0:
            recs.append(f"⚠️ 压缩债务：{self.compression_debt:.1f}（应尽快偿还）")

        if self.iterations_without_compress >= self.WARN_ITER_THRESHOLD:
            recs.append(f"⚠️ 连续{self.iterations_without_compress}次无压缩操作")

        if self.remaining_budget < self.total_budget * 0.2:
            recs.append(f"⚠️ 预算不足（剩余{self.remaining_budget:.1f}/"
                        f"{self.total_budget:.1f}），需压缩")

        # 下一迭代建议
        if self.history:
            last = self.history[-1]
            if last.net_change > 50 and last.compress_credit < 1:
                recs.append(f"💡 上次净增{last.net_change}行但压缩仅"
                            f"{last.compress_credit:.1f}积分，建议本轮增压缩")

        return recs

    def _save_record(self, record: IterationRecord):
        """保存记录到磁盘"""
        path = self.data_dir / f"iter_{record.iteration_id}.json"
        with open(path, "w") as f:
            json.dump(asdict(record), f, indent=2, default=str)

    def _load_history(self):
        """加载历史记录"""
        for f in sorted(self.data_dir.glob("iter_*.json")):
            try:
                with open(f) as fh:
                    data = json.load(fh)
                self.history.append(IterationRecord(**data))
            except (json.JSONDecodeError, KeyError):
                logger.warning(f"记录文件损坏: {f}")

        # 从历史重建状态
        if self.history:
            last = self.history[-1]
            self.total_budget = last.budget_remaining
            self.remaining_budget = last.budget_remaining
            # 注意：此处简化处理，完整状态重建需遍历所有记录

    def _log_iteration(self, record: IterationRecord):
        """打印摘要"""
        logger.info("=" * 50)
        logger.info(record.summary())
        if record.compress_actions:
            for a in record.compress_actions:
                logger.info(f"  🔧 {a['action_type']}: {a['description']} "
                            f"(-{a['lines_saved']}行, +{a['credit']}积分)")
        logger.info(self.status().summary())
        logger.info("=" * 50)


# ═══════════════════════════════════════════════
# CLI 入口
# ═══════════════════════════════════════════════

def get_status(data_dir: str = "data/budget") -> BudgetStatus:
    """便捷入口：获取当前预算状态"""
    manager = BudgetManager(Path(data_dir))
    return manager.status()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    manager = BudgetManager()

    print("=" * 50)
    print("  压缩预算状态")
    print("=" * 50)

    status = manager.status()
    print(f"  总预算:     {status.total_budget:.1f}")
    print(f"  已使用:     {status.used_budget:.1f}")
    print(f"  剩余:       {status.remaining_budget:.1f}")
    print(f"  压缩债务:   {status.compression_debt:.1f}")
    print(f"  连续无压缩: {status.iterations_without_compress}次")
    print(f"  冻结状态:   {'🔴 已冻结' if status.frozen else '🟢 正常'}")
    if status.frozen:
        print(f"  冻结原因:   {status.freeze_reason}")
    print("-" * 50)
    print("  建议:")
    for rec in status.recommendations:
        print(f"    {rec}")
    print("=" * 50)
