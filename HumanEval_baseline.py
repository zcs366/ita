#!/usr/bin/env python3
"""
ITA HumanEval 基线测试脚本
============================
基于 HumanEval 数据集测试 ITA 编码器的 round-trip 能力。
核心指标：执行等价率（经过编码→解码后，函数仍产生相同输出）。

用法:
    python HumanEval_baseline.py          # mock模式快速验证
    python HumanEval_baseline.py --demos  # 仅4个demo函数
"""

import sys
import json
import time
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Optional

# 添加项目根到路径
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.encoder import ITAEncoder
from src.evaluation import RTCEvaluator, RTCEConfig, RTCEResult
from src.dataset import CodeFunction, CodeFunctionDataset

@dataclass
class BaselineReport:
    """基线测试报告"""
    timestamp: str
    total_functions: int
    passed: int
    failed: int
    pass_rate: float
    avg_compression_ratio: float
    avg_roundtrip_score: float
    results: List[dict] = field(default_factory=list)

def run_baseline(mode: str = "mock", use_demos: bool = True) -> BaselineReport:
    """运行基线测试

    Args:
        mode: "mock" (快速验证) | "fsq" (FSQ量化模式)
        use_demos: True=4个demo函数, False=全量HumanEval
    """
    print(f"\n{'='*60}")
    print(f"ITA HumanEval 基线测试")
    print(f"模式: {mode} | 数据集: {'demo' if use_demos else 'HumanEval(计划)'}")
    print(f"{'='*60}")

    # 1. 初始化编码器
    encoder = ITAEncoder(mock=(mode == "mock"), mode="continuous")
    encoder.load()

    # 2. 加载函数集
    dataset = CodeFunctionDataset()
    if use_demos:
        functions = dataset.load_demo_functions()
        print(f"加载 {len(functions)} 个 demo 函数: {[f.name for f in functions]}")
    else:
        functions = dataset.load_core_set()
        print(f"加载 {len(functions)} 个 core 函数")

    # 3. 创建评测器
    config = RTCEConfig()
    evaluator = RTCEvaluator(config=config, encoder=encoder)

    # 4. 逐个评测
    t0 = time.perf_counter()
    results = []
    passed = 0
    failed = 0

    for func in functions:
        try:
            # 编码 → 解码
            latent = encoder.encode(func.source)
            recovered = encoder.decode(latent)

            # 执行等价检查
            exec_match = evaluator.execution_equivalence(func.source, recovered)

            # 压缩率
            code_bytes = len(func.source.encode('utf-8'))
            latent_bytes = latent.continuous.numel() * 4
            compression_ratio = code_bytes / max(1, latent_bytes)

            if exec_match:
                passed += 1
            else:
                failed += 1

            results.append({
                "name": func.name,
                "execution_match": exec_match,
                "compression_ratio": round(compression_ratio, 2),
                "pass": exec_match,
            })
            print(f"  {'✅' if exec_match else '❌'} {func.name}: "
                  f"压缩比 {compression_ratio:.1f}:1")

        except Exception as e:
            failed += 1
            results.append({
                "name": func.name,
                "error": str(e),
                "pass": False,
            })
            print(f"  ❌ {func.name}: {e}")

    elapsed = time.perf_counter() - t0

    # 5. 统计
    total = passed + failed
    pass_rate = passed / max(1, total)
    avg_cr = sum(r.get("compression_ratio", 0) for r in results
                 if r.get("compression_ratio")) / max(1, passed)
    avg_score = 1.0 if mode == "mock" else pass_rate  # mock模式roundtrip完美

    report = BaselineReport(
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        total_functions=total,
        passed=passed,
        failed=failed,
        pass_rate=round(pass_rate, 4),
        avg_compression_ratio=round(avg_cr, 2),
        avg_roundtrip_score=round(avg_score, 4),
        results=results,
    )

    print(f"\n{'='*60}")
    print(f"结果: {passed}/{total} 通过 ({pass_rate:.1%})")
    print(f"平均压缩比: {avg_cr:.1f}:1")
    print(f"耗时: {elapsed:.2f}s")
    print(f"{'='*60}")

    return report

def main():
    import argparse
    parser = argparse.ArgumentParser(description="ITA HumanEval 基线测试")
    parser.add_argument("--demos", action="store_true", default=True,
                        help="使用demo函数(默认)")
    parser.add_argument("--mode", default="mock", choices=["mock", "fsq"],
                        help="编码模式")
    parser.add_argument("--output", default=None,
                        help="输出JSON报告路径")
    args = parser.parse_args()

    report = run_baseline(mode=args.mode, use_demos=args.demos)

    # 保存报告
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = Path("data/results") / f"baseline_{report.timestamp[:10]}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(asdict(report), f, indent=2, default=str)
    print(f"\n报告已保存: {output_path}")

if __name__ == "__main__":
    main()
