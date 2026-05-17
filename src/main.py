"""
ITA 快速启动脚本 — Phase 1 验证

运行: python -m src.main

输出：环境检查 + demo 函数加载 + 框架就绪确认
"""

import sys
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)


def main():
    """ITA 启动入口"""
    print("=" * 60)
    print("  ITA — Intelligence-Transformation-Architecture")
    print("  代码语义编码与可逆压缩系统")
    print("=" * 60)
    print()

    from src import __version__
    from src.pipeline import ITAPipeline

    print(f"版本: {__version__}")
    print(f"Python: {sys.version.split()[0]}")
    print()

    pipeline = ITAPipeline()
    pipeline.run_phase1()

    print()
    print("✅ ITA Phase 1 框架就绪。")
    print("   下一站: W2 隐状态提取实现 → W3 投影层原型 → W4 基线数据")


if __name__ == "__main__":
    main()
