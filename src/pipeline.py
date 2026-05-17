"""
ITA Pipeline — 完整管线编排

将编码器、解码器、评测器、数据集组合为可执行的管线。

用法：
    from src.pipeline import ITAPipeline

    pipeline = ITAPipeline()
    pipeline.run_phase1()  # 准备与基线
"""

import logging
from typing import Optional

from src.config import TRAIN_CONFIG, EVAL_CONFIG, FSQ_CONFIG
from src.dataset import CodeFunctionDataset

logger = logging.getLogger(__name__)


class ITAPipeline:
    """ITA 完整管线"""

    def __init__(self):
        self.dataset = CodeFunctionDataset()
        self.encoder = None
        self.trainer = None
        self.evaluator = None

    def run_phase1(self):
        """Phase 1: 准备与基线 (Week 0-4)

        1. 环境检查 + 工具链验证
        2. Fork RTCE 基准
        3. 模型选型 + 隐状态提取验证
        4. 投影层原型
        5. 第一轮 RTCE 基线数据
        """
        logger.info("ITA Phase 1: 准备与基线 (W0-W4)")

        # W0: 环境检查
        self._check_environment()

        # W0: 加载 demo 函数
        demo = self.dataset.load_demo_functions()
        logger.info(f"Loaded {len(demo)} demo functions")
        for f in demo:
            ok = self.dataset.verify_syntax(f)
            logger.info(f"  {f.name}: syntax={'✅' if ok else '❌'}")

        logger.info("Phase 1 框架就绪。等待 W2-W4 逐步实现。")

    def _check_environment(self):
        """检查环境依赖"""
        import sys
        logger.info(f"Python {sys.version}")
        try:
            import torch
            logger.info(f"PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
        except ImportError:
            logger.warning("PyTorch not installed — will need it for training")
