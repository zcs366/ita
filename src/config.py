"""ITA Configuration — 配置与路径管理"""

import os
from pathlib import Path

# ── 项目根目录 ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
TESTS_DIR = PROJECT_ROOT / "tests"
DOCS_DIR = PROJECT_ROOT / "docs"

# ── 默认模型配置 ──
DEFAULT_ENCODER_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DEFAULT_DECODER_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# ── FSQ 量化器参数 ──
FSQ_CONFIG = {
    "levels": [8, 6, 5],        # 每维量化级数
    "latent_dim": 16,            # 隐空间维度
    "codebook_size": 8 * 6 * 5,  # 240 entries (自动计算)
    "commitment_cost": 0.25,
}

# ── 训练配置 ──
TRAIN_CONFIG = {
    "batch_size": 16,
    "learning_rate": 1e-4,
    "num_epochs": 100,
    "projection_dim": 64,
    "grad_clip": 1.0,
    "reconstruction_weight": 1.0,
    "quantization_weight": 0.1,
}

# ── 数据集 ──
DATASET_CONFIG = {
    "core_size": 500,       # M1 核心函数集
    "extended_size": 5000,  # M1 扩展函数集
    "max_func_length": 512, # 最长函数 token 数
}

# ── 评测配置 ──
EVAL_CONFIG = {
    "rtce_threshold": 0.7,      # M1 通过标准：执行等价率 ≥70%
    "compression_ratio": 100,   # 压缩率目标 ≥100:1
    "roundtrip_timeout_ms": 2000,  # 单次 round-trip <2s
}

# ── 路径 ──
def ensure_dirs():
    """确保所有数据目录存在"""
    for d in [DATA_DIR, DATA_DIR / "models", DATA_DIR / "datasets",
              DATA_DIR / "experiments", DATA_DIR / "results"]:
        d.mkdir(parents=True, exist_ok=True)

ensure_dirs()
