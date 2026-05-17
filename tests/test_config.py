"""ITA 测试 — 配置加载"""

import pytest
from src.config import FSQ_CONFIG, TRAIN_CONFIG, EVAL_CONFIG


class TestConfig:
    """配置有效性测试"""

    def test_fsq_config(self):
        """FSQ 配置完整性"""
        assert "levels" in FSQ_CONFIG
        assert "latent_dim" in FSQ_CONFIG
        assert len(FSQ_CONFIG["levels"]) >= 2

        # codebook_size = product of levels
        expected = 1
        for l in FSQ_CONFIG["levels"]:
            expected *= l
        assert FSQ_CONFIG.get("codebook_size", 0) == expected

    def test_train_config(self):
        """训练配置完整性"""
        assert TRAIN_CONFIG["learning_rate"] > 0
        assert TRAIN_CONFIG["batch_size"] >= 1
        assert TRAIN_CONFIG["projection_dim"] > 0

    def test_eval_config(self):
        """评测配置合理性"""
        assert 0 < EVAL_CONFIG["rtce_threshold"] <= 1.0
        assert EVAL_CONFIG["compression_ratio"] >= 10
