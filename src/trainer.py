"""
ITA Trainer — 训练循环与实验管理

训练策略：
    1. 冻结 backbone，只训练投影层 + FSQ
    2. 重建损失 (MSE + 执行等价软约束)
    3. 量化损失 (FSQ commitment)
    4. 梯度裁剪防不稳定

用法：
    from src.trainer import ITATrainer

    trainer = ITATrainer(config=None, encoder=None)
    trainer.train(dataset, num_epochs=100)
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ExperimentResult:
    """单次实验结果"""
    epoch: int = 0
    reconstruction_loss: float = 0.0
    quantization_loss: float = 0.0
    total_loss: float = 0.0
    compression_ratio: float = 0.0
    execution_equivalence: float = 0.0
    roundtrip_score: float = 0.0


class ITATrainer:
    """ITA 训练器"""

    def __init__(self, config: Optional[dict] = None, encoder=None):
        self.config = config or {}
        self.encoder = encoder
        self.results: List[ExperimentResult] = []

    def train(self, dataset, num_epochs: int = 100):
        """训练投影层 + FSQ 量化器

        Args:
            dataset: CodeFunctionDataset 实例
            num_epochs: 训练轮数
        """
        raise NotImplementedError("W3-W4: 训练循环实现")

    def evaluate(self, dataset) -> ExperimentResult:
        """在验证集上评测"""
        raise NotImplementedError("W4: 评测实现")

    def save_checkpoint(self, path: Path):
        """保存模型检查点"""
        raise NotImplementedError("W5: checkpoint 实现")

    def load_checkpoint(self, path: Path):
        """加载模型检查点"""
        raise NotImplementedError("W5: checkpoint 加载")
