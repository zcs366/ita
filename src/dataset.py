"""
Code Dataset — 代码函数数据集构建与管理

职责：
    - 从开源仓库收集 Python 函数
    - 按复杂度分级（simple / medium / complex）
    - 提供 core set (500) + extended set (5000)
    - 函数过滤：去重、有效语法、可执行

用法：
    from src.dataset import CodeFunctionDataset, load_demo_dataset

    dataset = CodeFunctionDataset()
    dataset.load_core_set()       # 500 核心函数
    dataset.load_extended_set()   # 5000 扩展函数
"""

import ast
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class CodeFunction:
    """单个代码函数"""
    name: str
    source: str            # 源码文本
    ast_tree: str = ""     # AST 字符串表示
    complexity: str = "simple"  # simple / medium / complex
    source_repo: str = ""       # 来源仓库
    verified: bool = False      # 是否通过语法验证


class CodeFunctionDataset:
    """代码函数数据集"""

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or Path("data/datasets")
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.core_set: List[CodeFunction] = []
        self.extended_set: List[CodeFunction] = []

    def load_demo_functions(self) -> List[CodeFunction]:
        """加载内置 demo 函数（快速验证用）"""
        funcs = [
            CodeFunction(
                name="factorial",
                source="""def factorial(n: int) -> int:
    if n <= 1:
        return 1
    return n * factorial(n - 1)""",
                complexity="simple",
            ),
            CodeFunction(
                name="quicksort",
                source="""def quicksort(arr: list) -> list:
    if len(arr) <= 1:
        return arr
    pivot = arr[0]
    left = [x for x in arr[1:] if x <= pivot]
    right = [x for x in arr[1:] if x > pivot]
    return quicksort(left) + [pivot] + quicksort(right)""",
                complexity="medium",
            ),
            CodeFunction(
                name="merge_dicts",
                source="""from typing import Dict, Any

def merge_dicts(d1: Dict[str, Any], d2: Dict[str, Any]) -> Dict[str, Any]:
    result = d1.copy()
    for k, v in d2.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = merge_dicts(result[k], v)
        else:
            result[k] = v
    return result""",
                complexity="medium",
            ),
            CodeFunction(
                name="decorator_timer",
                source="""import time
from functools import wraps
from typing import Callable, Any

def timer(func: Callable) -> Callable:
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"{func.__name__} took {elapsed:.4f}s")
        return result
    return wrapper""",
                complexity="complex",
            ),
        ]
        return funcs

    def verify_syntax(self, func: CodeFunction) -> bool:
        """验证函数语法"""
        try:
            tree = ast.parse(func.source)
            func.ast_tree = ast.dump(tree, indent=2)
            func.verified = True
            return True
        except SyntaxError as e:
            logger.warning(f"Syntax error in {func.name}: {e}")
            func.verified = False
            return False

    def load_core_set(self, path: Optional[Path] = None) -> List[CodeFunction]:
        """加载核心集 (500 functions)"""
        path = path or self.data_dir / "core_set.json"
        if path.exists():
            with open(path) as f:
                data = json.load(f)
            self.core_set = [CodeFunction(**d) for d in data]
        else:
            # 暂用 demo 函数
            logger.info("Core set not found, using demo functions")
            self.core_set = self.load_demo_functions()
            for f in self.core_set:
                self.verify_syntax(f)
        return self.core_set

    def save_core_set(self, path: Optional[Path] = None):
        """保存核心集"""
        path = path or self.data_dir / "core_set.json"
        with open(path, "w") as f:
            json.dump([vars(f) for f in self.core_set], f, indent=2, default=str)
        logger.info(f"Core set saved to {path} ({len(self.core_set)} functions)")
