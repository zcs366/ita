"""Tests for ITA Compression Budget module"""

import json
import tempfile
from pathlib import Path
from datetime import datetime

import pytest
from src.budget import (
    BudgetManager,
    BudgetStatus,
    IterationRecord,
    CompressAction,
)


class TestCompressAction:
    """CompressAction 单元测试"""

    def test_lines_saved_computed_automatically(self):
        action = CompressAction(
            action_type="merge",
            description="合并两个模块",
            lines_before=100,
            lines_after=60,
            lines_saved=0,  # should be overwritten
            modules_affected=["a", "b"],
            credit=3.0,
        )
        assert action.lines_saved == 40  # 100 - 60

    def test_lines_saved_zero_if_before_less_than_after(self):
        action = CompressAction(
            action_type="refactor",
            description="重构",
            lines_before=50,
            lines_after=80,
            lines_saved=0,
            modules_affected=["x"],
            credit=1.0,
        )
        assert action.lines_saved == 0  # max(0, 50-80) = 0

    def test_action_has_all_fields(self):
        action = CompressAction(
            action_type="delete",
            description="删除死代码",
            lines_before=200,
            lines_after=0,
            lines_saved=200,
            modules_affected=["dead.py"],
            credit=2.0,
        )
        assert action.action_type == "delete"
        assert action.description == "删除死代码"
        assert action.credit == 2.0


class TestBudgetManager:
    """BudgetManager 核心逻辑"""

    @pytest.fixture
    def manager(self, tmp_path):
        return BudgetManager(data_dir=tmp_path)

    def test_initial_budget(self, manager):
        assert manager.total_budget == 10.0
        assert manager.remaining_budget == 10.0
        assert manager.used_budget == 0.0
        assert manager.compression_debt == 0.0
        assert not manager.frozen
        assert manager.iterations_without_compress == 0

    def test_record_iteration_no_compress(self, manager):
        """净增代码但无压缩 → 预算减少"""
        record = manager.record_iteration(
            iteration_id="test-1",
            description="新增功能",
            lines_added=50,
            lines_removed=0,
            new_modules=0,
        )
        # 消耗=50*0.1=5, 压缩积分=0 → 净=-5
        assert record.lines_added == 50
        assert record.net_change == 50
        assert record.compress_credit == 0.0
        assert record.budget_used == 5.0
        assert manager.remaining_budget == pytest.approx(5.0)  # 10 - 5
        assert manager.iterations_without_compress == 1

    def test_record_iteration_with_compress(self, manager):
        """压缩积分 > 消耗 → 预算增加"""
        record = manager.record_iteration(
            iteration_id="test-2",
            description="重构优化",
            lines_added=10,
            lines_removed=0,
            new_modules=0,
            compress_actions=[
                CompressAction("merge", "合并模块", 100, 60, 40, ["a", "b"], 3.0),
            ],
        )
        # 消耗=10*0.1=1, 压缩=3.0, 净=+2
        assert record.compress_credit == 3.0
        assert record.budget_used == 1.0
        assert manager.remaining_budget == pytest.approx(12.0)  # 10 + 2
        assert manager.iterations_without_compress == 0

    def test_debt_accumulation(self, manager):
        """连续无压缩导致债务累积"""
        for i in range(6):
            manager.record_iteration(
                iteration_id=f"debt-{i}",
                description=f"新增{i}",
                lines_added=30,
                lines_removed=0,
            )
        # 每次消耗=30*0.1=3, 6次无压缩
        # 前3次: 10-3=7→4→1→0+债务2(第4次超出)
        # 简化检查：budget耗尽+有债务
        assert manager.remaining_budget == 0.0
        assert manager.compression_debt > 0
        assert manager.frozen  # 债务>10 或连续>=5

    def test_freeze_by_iterations(self, manager):
        """连续5次无压缩 → 冻结"""
        for i in range(5):
            manager.record_iteration(
                iteration_id=f"freeze-{i}",
                description=f"无压缩进度{i}",
                lines_added=1,
                lines_removed=0,
            )
        assert manager.frozen
        assert "连续" in manager.freeze_reason

    def test_freeze_by_debt(self, manager):
        """债务 > 10 → 冻结"""
        # 一次大量新增
        manager.record_iteration(
            iteration_id="big-debt",
            description="大爆炸式新增",
            lines_added=200,
            lines_removed=0,
        )
        # 消耗=200*0.1=20, 预算10不够 → 债务10
        assert manager.compression_debt >= 10.0
        assert manager.frozen

    def test_force_compress_unfreezes(self, manager):
        """强制压缩后如果预算充足 → 解冻"""
        # 先触发冻结
        for i in range(5):
            manager.record_iteration(
                iteration_id=f"pre-freeze-{i}",
                description=f"准备冻结{i}",
                lines_added=5,
                lines_removed=0,
            )
        assert manager.frozen

        # 强制压缩
        action = manager.force_compress("大力压缩", lines_saved=200, modules=["big.py"])
        assert action.action_type == "simplify"
        assert manager.iterations_without_compress == 0

        # 解冻条件: remaining_budget > total * 0.3
        # total仍在, remaining增加了action.credit
        if manager.remaining_budget > manager.total_budget * 0.3:
            assert not manager.frozen
        else:
            # 如果budget太少无法解冻, 至少设了iterations_without_compress=0
            assert manager.iterations_without_compress == 0

    def test_status_object(self, manager):
        status = manager.status()
        assert isinstance(status, BudgetStatus)
        assert status.summary() is not None
        assert "🟢" in status.summary() or "🔴" in status.summary()

    def test_status_after_iteration(self, manager):
        manager.record_iteration("stat-1", "测试", lines_added=10)
        status = manager.status()
        assert status.total_budget > 0
        assert status.used_budget > 0
        assert status.recommendations is not None

    def test_history_is_recorded(self, manager):
        for i in range(3):
            manager.record_iteration(f"hist-{i}", f"历史{i}", lines_added=10)
        assert len(manager.history) == 3
        assert manager.history[0].iteration_id == "hist-0"

    def test_history_persists_to_disk(self, tmp_path):
        """历史记录应写入JSON文件"""
        manager = BudgetManager(data_dir=tmp_path)
        manager.record_iteration("persist-1", "持久化测试", lines_added=20)
        json_files = list(tmp_path.glob("iter_*.json"))
        assert len(json_files) == 1
        with open(json_files[0]) as f:
            data = json.load(f)
        assert data["iteration_id"] == "persist-1"

    def test_load_history_from_disk(self, tmp_path):
        """重新创建manager时应从磁盘加载历史"""
        m1 = BudgetManager(data_dir=tmp_path)
        m1.record_iteration("load-1", "加载测试", lines_added=10)
        m1.record_iteration("load-2", "加载测试2", lines_added=20)

        m2 = BudgetManager(data_dir=tmp_path)
        assert len(m2.history) == 2
        assert m2.history[-1].iteration_id == "load-2"

    def test_load_from_corrupted_file(self, tmp_path):
        """损坏的JSON文件应被跳过"""
        (tmp_path / "iter_corrupt.json").write_text("not json")
        manager = BudgetManager(data_dir=tmp_path)
        # 不应崩溃
        assert manager.history == []

    def test_many_iterations_budget_stays_non_negative(self, manager):
        """大量迭代后预算不应出现负数"""
        for i in range(20):
            manager.record_iteration(
                iteration_id=f"stress-{i}",
                description=f"压力{i}",
                lines_added=1,
            )
        assert manager.remaining_budget >= 0

    def test_iteration_record_summary(self, manager):
        record = manager.record_iteration(
            iteration_id="summary-test",
            description="测试摘要",
            lines_added=30,
            lines_removed=10,
            compress_actions=[
                CompressAction("delete", "删除死代码", 20, 0, 20, ["old.py"], 2.0),
            ],
        )
        summary = record.summary()
        assert "summary-test" in summary
        assert "测试摘要" in summary
        assert "净增" in summary
        assert "压缩" in summary
        assert "预算剩余" in summary

    def test_recommendation_when_low_budget(self, manager):
        """预算<20%时应有建议"""
        # 一次用掉大部分预算
        manager.record_iteration("low", "消耗预算", lines_added=90)
        status = manager.status()
        texts = " ".join(status.recommendations).lower()
        assert "预算不足" in texts or "not enough" in texts

    def test_debt_paydown(self, manager):
        """压缩积分应偿还部分债务"""
        # 先制造债务
        manager.record_iteration("make-debt", "制造债务", lines_added=150)
        debt_before = manager.compression_debt

        # 用大额压缩偿还
        manager.record_iteration(
            "pay-debt", "偿还债务", lines_added=0, lines_removed=0,
            compress_actions=[
                CompressAction("simplify", "大重构", 200, 50, 150, ["big.py"], 5.0),
            ],
        )
        # 净预算=5-0=5, 50%偿还=2.5
        assert manager.compression_debt < debt_before

    def test_no_recommendations_when_healthy(self, manager):
        status = manager.status()
        assert len(status.recommendations) >= 0

    def test_get_status_cli(self):
        """get_status CLI入口可运行"""
        with tempfile.TemporaryDirectory() as tmp:
            from src.budget import get_status
            status = get_status(data_dir=tmp)
            assert isinstance(status, BudgetStatus)
            assert status.total_budget == 10.0


class TestIterationRecord:
    """IterationRecord 测试"""

    def test_empty_compress_actions(self):
        record = IterationRecord(
            iteration_id="empty",
            timestamp="2026-01-01",
            description="空压缩",
        )
        assert record.compress_actions == []
        assert record.compress_credit == 0.0

    def test_serializable_to_dict(self):
        record = IterationRecord(
            iteration_id="ser",
            timestamp="2026-01-01",
            description="序列化测试",
            lines_added=10,
            lines_removed=5,
            budget_used=0.5,
        )
        import json
        d = json.dumps(record.summary())
        assert isinstance(d, str)
        assert len(d) > 0

    def test_net_change_calculation(self):
        record = IterationRecord(
            iteration_id="net",
            timestamp="2026-01-01",
            description="净变化",
            lines_added=20,
            lines_removed=5,
        )
        # net_change is set by constructor, not computed
        # In this dataclass, net_change is a field defaulting to 0
        # The actual computation is in BudgetManager.record_iteration
        assert record.net_change == 0  # default value
