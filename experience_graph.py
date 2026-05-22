#!/usr/bin/env python3
"""
Solvita 轻量经验图原型 (SQLite版)
===================================
基于 Solvita 论文的图结构化知识网络理念，用 SQLite + numpy 实现最小可行版本。

核心理念：
    不修改 LLM 权重，在外部搭建"经验图"——
    每次工具调用/任务完成后，用结果信号更新图边权重，
    下次类似任务时从图中检索最优策略/工具组合。

数据模型：
    节点: TASK(任务类型) / STRATEGY(策略) / TOOL(工具) / RESULT(结果类型) / PATTERN(成功模式)
    边:   (u, v, weight_vector) — weight = [success_rate, avg_duration, relevance, confidence]

用法:
    python experience_graph.py                           # 演示建图+查询
    python experience_graph.py --feedback tool_name=xxx  # 单次反馈
"""

import os
import sys
import time
import json
import sqlite3
import hashlib
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
import numpy as np

DB_PATH = Path(os.environ.get("EXP_GRAPH_DB", 
    str(Path(__file__).resolve().parent / "data" / "experience_graph.db")))

# ═══════════════════════════════════════════════
# 数据模型
# ═══════════════════════════════════════════════

@dataclass
class GraphNode:
    """经验图节点"""
    node_id: str           # 唯一标识 (hash)
    node_type: str         # TASK | STRATEGY | TOOL | RESULT | PATTERN
    label: str             # 人类可读标签
    metadata: dict = field(default_factory=dict)  # 额外属性

@dataclass
class GraphEdge:
    """经验图边（带权重向量）"""
    source: str            # 源节点ID
    target: str            # 目标节点ID
    edge_type: str         # LEADS_TO | USES | PRODUCES | AVOIDS
    success_rate: float = 0.5    # 成功率 [0,1]
    avg_duration_ms: float = 0.0 # 平均耗时(ms)
    relevance: float = 0.5       # 相关性 [0,1]
    confidence: float = 0.5      # 置信度 [0,1]
    sample_count: int = 0        # 样本数（EMA更新权重）

# ═══════════════════════════════════════════════
# 数据库层
# ═══════════════════════════════════════════════

class ExperienceGraphDB:
    """SQLite 经验图存储"""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS nodes (
        node_id TEXT PRIMARY KEY,
        node_type TEXT NOT NULL,
        label TEXT NOT NULL,
        metadata_json TEXT DEFAULT '{}',
        created_at REAL DEFAULT (strftime('%s','now')),
        last_updated REAL DEFAULT (strftime('%s','now'))
    );

    CREATE TABLE IF NOT EXISTS edges (
        source TEXT NOT NULL,
        target TEXT NOT NULL,
        edge_type TEXT NOT NULL,
        success_rate REAL DEFAULT 0.5,
        avg_duration_ms REAL DEFAULT 0.0,
        relevance REAL DEFAULT 0.5,
        confidence REAL DEFAULT 0.5,
        sample_count INTEGER DEFAULT 0,
        created_at REAL DEFAULT (strftime('%s','now')),
        PRIMARY KEY (source, target, edge_type),
        FOREIGN KEY (source) REFERENCES nodes(node_id),
        FOREIGN KEY (target) REFERENCES nodes(node_id)
    );

    CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source);
    CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target);
    CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(node_type);
    """

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.executescript(self.SCHEMA)
        self.conn.commit()

    # ── 节点操作 ──

    def upsert_node(self, node: GraphNode):
        self.conn.execute("""
            INSERT OR REPLACE INTO nodes (node_id, node_type, label, metadata_json, last_updated)
            VALUES (?, ?, ?, ?, strftime('%s','now'))
        """, (node.node_id, node.node_type, node.label, json.dumps(node.metadata)))
        self.conn.commit()

    def get_node(self, node_id: str) -> Optional[GraphNode]:
        row = self.conn.execute(
            "SELECT * FROM nodes WHERE node_id=?", (node_id,)
        ).fetchone()
        if not row:
            return None
        return GraphNode(
            node_id=row[0], node_type=row[1], label=row[2],
            metadata=json.loads(row[3]) if row[3] else {},
        )

    def get_nodes_by_type(self, node_type: str) -> List[GraphNode]:
        rows = self.conn.execute(
            "SELECT * FROM nodes WHERE node_type=?", (node_type,)
        ).fetchall()
        return [GraphNode(r[0], r[1], r[2],
                metadata=json.loads(r[3]) if r[3] else {}) for r in rows]

    # ── 边操作 ──

    def upsert_edge(self, edge: GraphEdge):
        self.conn.execute("""
            INSERT OR REPLACE INTO edges
            (source, target, edge_type, success_rate, avg_duration_ms, relevance, confidence, sample_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (edge.source, edge.target, edge.edge_type,
              edge.success_rate, edge.avg_duration_ms,
              edge.relevance, edge.confidence, edge.sample_count))
        self.conn.commit()

    def get_edges_from(self, source_id: str) -> List[GraphEdge]:
        rows = self.conn.execute(
            "SELECT * FROM edges WHERE source=?", (source_id,)
        ).fetchall()
        return [GraphEdge(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7])
                for r in rows]

    def get_edges_to(self, target_id: str) -> List[GraphEdge]:
        rows = self.conn.execute(
            "SELECT * FROM edges WHERE target=?", (target_id,)
        ).fetchall()
        return [GraphEdge(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7])
                for r in rows]

    # ── 图遍历 ──

    def beam_search(self, start_node_id: str, k: int = 5,
                    min_confidence: float = 0.3) -> List[Tuple[List[str], float]]:
        """从起始节点出发的简单束搜索

        返回 top-K 路径 (node_ids, composite_score)
        score = Σ (success_rate * relevance * confidence) / depth
        """
        visited = set()
        beam = [(start_node_id, [start_node_id], 1.0)]  # (当前节点, 路径, 累计分数)

        for depth in range(3):  # 最多3跳
            candidates = []
            for current, path, cum_score in beam:
                for edge in self.get_edges_from(current):
                    if edge.target in visited:
                        continue
                    if edge.confidence < min_confidence:
                        continue
                    edge_score = edge.success_rate * edge.relevance * edge.confidence
                    new_score = (cum_score * depth + edge_score) / (depth + 1)
                    new_path = path + [edge.target]
                    candidates.append((edge.target, new_path, new_score))

            if not candidates:
                break

            # 取 top-K
            candidates.sort(key=lambda x: x[2], reverse=True)
            beam = candidates[:k]
            for _, path, _ in beam:
                visited.add(path[-1])

        return [(path, round(score, 4)) for _, path, score in beam]

    def stats(self) -> dict:
        """统计信息"""
        n_nodes = self.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        n_edges = self.conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        avg_sr = self.conn.execute(
            "SELECT AVG(success_rate) FROM edges WHERE sample_count > 0"
        ).fetchone()[0] or 0.0
        return {"nodes": n_nodes, "edges": n_edges, "avg_success_rate": round(avg_sr, 4)}

# ═══════════════════════════════════════════════
# RL 信号接口
# ═══════════════════════════════════════════════

class RLFeedback:
    """将工具调用结果转化为 RL 信号，更新图权重"""

    def __init__(self, db: ExperienceGraphDB, alpha: float = 0.1):
        self.db = db
        self.alpha = alpha  # EMA 平滑因子

    def feedback(self, tool_name: str, success: bool,
                 duration_ms: float,
                 task_type: str = "general",
                 strategy: str = "default"):
        """记录一次工具调用的反馈

        Args:
            tool_name: 工具名称
            success: 是否成功
            duration_ms: 耗时(毫秒)
            task_type: 任务类型
            strategy: 使用策略
        """

        # 1. 确保节点存在
        for ntype, nid, label in [
            ("TASK", f"task:{task_type}", task_type),
            ("TOOL", f"tool:{tool_name}", tool_name),
            ("STRATEGY", f"strategy:{strategy}", strategy),
            ("RESULT", f"result:{'success' if success else 'failure'}_{int(time.time())}",
             "success" if success else "failure"),
        ]:
            self.db.upsert_node(GraphNode(nid, ntype, label))

        # 2. 更新/创建边 (EMA更新权重)
        for src, tgt, etype in [
            (f"task:{task_type}", f"strategy:{strategy}", "LEADS_TO"),
            (f"strategy:{strategy}", f"tool:{tool_name}", "USES"),
            (f"tool:{tool_name}", f"result:{'success' if success else 'failure'}_{int(time.time())}", "PRODUCES"),
        ]:
            existing = self._get_edge(src, tgt, etype)
            if existing:
                n = existing.sample_count + 1
                ema = lambda old, new: old * (1 - self.alpha) + new * self.alpha
                self.db.upsert_edge(GraphEdge(
                    src, tgt, etype,
                    success_rate=ema(existing.success_rate, 1.0 if success else 0.0),
                    avg_duration_ms=ema(existing.avg_duration_ms, duration_ms),
                    relevance=max(existing.relevance, 0.5),
                    confidence=min(ema(existing.confidence, 1.0), 1.0),
                    sample_count=n,
                ))
            else:
                self.db.upsert_edge(GraphEdge(
                    src, tgt, etype,
                    success_rate=1.0 if success else 0.0,
                    avg_duration_ms=duration_ms,
                    relevance=0.5, confidence=0.5,
                    sample_count=1,
                ))

    def _get_edge(self, src: str, tgt: str, etype: str) -> Optional[GraphEdge]:
        row = self.db.conn.execute(
            "SELECT * FROM edges WHERE source=? AND target=? AND edge_type=?",
            (src, tgt, etype)
        ).fetchone()
        if not row:
            return None
        return GraphEdge(row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7])

# ═══════════════════════════════════════════════
# 路由查询
# ═══════════════════════════════════════════════

def query_best_strategy(db: ExperienceGraphDB, task_type: str,
                        tool_name: Optional[str] = None) -> List[dict]:
    """给定任务类型，从经验图中查询最佳策略/工具

    Returns:
        [{strategy, tool, success_rate, confidence, sample_count}, ...]
    """
    task_id = f"task:{task_type}"
    results = []

    # 1. 从task出发，找LEADS_TO的策略
    edges = db.get_edges_from(task_id)
    for e in edges:
        if e.edge_type != "LEADS_TO":
            continue
        strategy_node = db.get_node(e.target)
        if not strategy_node:
            continue

        # 2. 从策略出发，找USES的工具
        tool_edges = db.get_edges_from(e.target)
        for te in tool_edges:
            if te.edge_type != "USES":
                continue
            tool_node = db.get_node(te.target)
            if not tool_node:
                continue
            if tool_name and tool_name not in tool_node.label:
                continue

            results.append({
                "strategy": strategy_node.label,
                "tool": tool_node.label,
                "success_rate": round(te.success_rate, 3),
                "confidence": round(te.confidence, 3),
                "sample_count": te.sample_count,
                "composite_score": round(
                    te.success_rate * te.relevance * te.confidence, 4),
            })

    results.sort(key=lambda x: x["composite_score"], reverse=True)
    return results

# ═══════════════════════════════════════════════
# 演示
# ═══════════════════════════════════════════════

def demo():
    """演示：建图 → 反馈 → 查询"""
    print("Solvita 轻量经验图原型 v1.0\n")

    db = ExperienceGraphDB()
    fb = RLFeedback(db)

    # 收割信号：模拟几次工具调用的结果
    signals = [
        ("web_search", True, 1200, "research", "parallel_search"),
        ("web_search", True, 900, "research", "parallel_search"),
        ("web_search", False, 3500, "research", "sequential_pipeline"),
        ("web_extract", True, 500, "research", "parallel_search"),
        ("web_extract", True, 800, "research", "sequential_pipeline"),
        ("web_extract", False, 4200, "research", "sequential_pipeline"),
        ("web_search", True, 1100, "code_generation", "sequential_pipeline"),
        ("terminal", True, 200, "code_generation", "direct_exec"),
        ("terminal", True, 150, "code_generation", "direct_exec"),
    ]

    for tool, success, dur, task, strategy in signals:
        fb.feedback(tool, success, dur, task, strategy)

    print(f"📊 图统计: {db.stats()}")
    print()

    # 查询：对 "research" 任务，最优策略是什么？
    print("🔍 查询 research 任务的最佳策略:")
    for r in query_best_strategy(db, "research"):
        print(f"  策略={r['strategy']} | 工具={r['tool']} "
              f"| 成功率={r['success_rate']} | 样本={r['sample_count']} "
              f"| 得分={r['composite_score']}")

    # 查询：对 "code_generation" 任务
    print("\n🔍 查询 code_generation 任务的最佳策略:")
    for r in query_best_strategy(db, "code_generation"):
        print(f"  策略={r['strategy']} | 工具={r['tool']} "
              f"| 成功率={r['success_rate']} | 样本={r['sample_count']} "
              f"| 得分={r['composite_score']}")

    # 束搜索
    print("\n🔍 束搜索从 research 任务出发的路径:")
    paths = db.beam_search("task:research", k=3)
    for path, score in paths:
        print(f"  {' → '.join([p.split(':')[1] for p in path])} (得分: {score})")


if __name__ == "__main__":
    # 支持 --feedback 命令行
    if len(sys.argv) > 1 and sys.argv[1] == "--feedback":
        tool_name = sys.argv[2] if len(sys.argv) > 2 else "unknown"
        success = True
        db = ExperienceGraphDB()
        fb = RLFeedback(db)
        fb.feedback(tool_name, success, 0.0,
                    task_type="manual_feedback")
        print(f"反馈已记录: {tool_name} {'✅' if success else '❌'}")
    else:
        demo()
