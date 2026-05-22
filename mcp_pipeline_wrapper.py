#!/usr/bin/env python3
"""
MCP Gateway — Sequential Pipeline + Parallel Fan-Out 封装
=========================================================
基于 MCP in the Wild 论文的五种组合模式分类法，
为 Hermes Agent 的 native-mcp skill 添加编排层。

已实现:
  P1: Sequential Pipeline    — 链式调用，前序输出作为后序输入
  P2: Parallel Fan-Out       — 并发查询多服务器
  P3: Cross-Reference        — 跨源验证（三角测绘）
  P4: Iterative Refinement   — 带收敛控制的迭代引擎

注册为 Hermes Agent 工具后可通过 tool call 调用。

用法:
    python mcp_pipeline_wrapper.py                    # 演示
    python mcp_pipeline_wrapper.py --demo sequential  # 单一模式演示
"""

import asyncio
import json
import time
import hashlib
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Callable, Optional, Tuple
from enum import Enum
import math


# ═══════════════════════════════════════════════
# 模式定义（来自 MCP in the Wild 论文）
# ═══════════════════════════════════════════════

class Pattern(str, Enum):
    SEQUENTIAL = "sequential"          # P1
    PARALLEL_FANOUT = "parallel_fanout" # P2
    CROSS_REFERENCE = "cross_reference"  # P3
    ITERATIVE_REFINE = "iterative_refine" # P4
    DOMAIN_BRIDGE = "domain_bridge"      # P5


# ═══════════════════════════════════════════════
# 数据模型
# ═══════════════════════════════════════════════

@dataclass
class PipeStep:
    """流水线步骤"""
    server: str          # 目标MCP服务器
    tool: str            # 工具名
    params: dict = field(default_factory=dict)
    extract_key: str = ""  # 从输出中提取哪个字段传给下一步

@dataclass
class PipelineResult:
    """编排结果"""
    pattern: str
    steps: List[dict] = field(default_factory=list)
    merged_output: Any = None
    cross_ref_confidence: Optional[float] = None
    iterations: int = 0
    elapsed_ms: float = 0.0
    error: Optional[str] = None


# ═══════════════════════════════════════════════
# 模拟MCP工具调用（真实环境用 native-mcp）
# ═══════════════════════════════════════════════

MOCK_SERVERS = {
    "arxiv": {
        "search_papers": lambda q: {
            "papers": [
                {"title": f"Paper on {q}", "arxiv_id": "2501.00001", "abstract": f"Abstract about {q}..."},
                {"title": f"Another study of {q}", "arxiv_id": "2501.00002", "abstract": f"Finding on {q}"},
            ]
        },
        "get_paper": lambda id: {"arxiv_id": id, "full_text": f"Full text of {id}"},
    },
    "pubmed": {
        "pubmed_search": lambda q: {
            "articles": [
                {"pmid": "12345678", "title": f"Clinical trial: {q}", "journal": "Lancet"},
                {"pmid": "12345679", "title": f"RCT of {q}", "journal": "NEJM"},
            ]
        },
    },
    "firecrawl": {
        "search": lambda q: {"results": [{"url": f"https://example.com/{q}", "snippet": f"Info on {q}"}]},
        "scrape": lambda url: {"content": f"Full page content of {url}"},
    },
    "memory": {
        "create_entities": lambda entities: {"created": len(entities) if isinstance(entities, list) else 0},
        "create_relations": lambda rels: {"created": len(rels.get("relations", [])) if isinstance(rels, dict) else 0},
        "read_graph": lambda: {"entities": 14, "relations": 11},
    },
}


async def mock_mcp_call(server: str, tool: str, params: dict = None) -> dict:
    """模拟一次MCP工具调用"""
    params = params or {}

    if server in MOCK_SERVERS and tool in MOCK_SERVERS[server]:
        func = MOCK_SERVERS[server][tool]
        # 解析参数
        args = {}
        if "query" in params:
            args["q"] = params["query"]
        elif "url" in params:
            args["url"] = params["url"]
        elif "entities" in params:
            args["entities"] = params["entities"]
        elif "relations" in params:
            args["relations"] = params["relations"]

        try:
            if args:
                result = func(**args)
            else:
                result = func()
            return {"success": True, "data": result}
        except Exception as e:
            return {"success": False, "error": str(e)}

    return {"success": False, "error": f"Unknown server/tool: {server}/{tool}"}


# ═══════════════════════════════════════════════
# 编排引擎
# ═══════════════════════════════════════════════

class MCPOrchestrator:
    """MCP编排引擎"""

    def __init__(self, mcp_client=None):
        """
        Args:
            mcp_client: Hermes Agent 的 MCP 客户端（真实环境）。
                        None 时使用 mock 服务器。
        """
        self.client = mcp_client
        self.results: List[PipelineResult] = []

    async def _call_tool(self, server: str, tool: str, params: dict = None) -> dict:
        """调用MCP工具（真实或mock）"""
        if self.client:
            # 真实MCP调用（简化接口）
            result = await self.client.call_tool(server, tool, params or {})
            return result
        return await mock_mcp_call(server, tool, params)

    # ── P1: Sequential Pipeline ──

    async def sequential_pipeline(self, steps: List[PipeStep]) -> PipelineResult:
        """顺序流水线：每步的输出作为下一步的输入"""
        t0 = time.perf_counter()
        output = {}
        step_logs = []

        for i, step in enumerate(steps):
            # 从上一步输出中提取值作为本步参数
            params = dict(step.params)
            if i > 0 and step.extract_key:
                # 从上一轮输出中提取
                prev_output = step_logs[-1]["output"]
                if isinstance(prev_output, dict) and step.extract_key in prev_output:
                    params["query"] = prev_output[step.extract_key]

            result = await self._call_tool(step.server, step.tool, params)
            output_data = result.get("data", {})

            step_logs.append({
                "step": i + 1,
                "server": step.server,
                "tool": step.tool,
                "params": params,
                "success": result.get("success", False),
                "output": output_data,
                "error": result.get("error"),
            })

            if not result.get("success"):
                return PipelineResult(
                    pattern="sequential",
                    steps=step_logs,
                    elapsed_ms=(time.perf_counter() - t0) * 1000,
                    error=result.get("error", f"Step {i+1} failed"),
                )

        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        return PipelineResult(
            pattern="sequential",
            steps=step_logs,
            merged_output={"last_output": step_logs[-1]["output"] if step_logs else {}},
            elapsed_ms=elapsed,
        )

    # ── P2: Parallel Fan-Out ──

    async def parallel_fanout(self, query: str,
                               server_tools: List[Tuple[str, str]]) -> PipelineResult:
        """并行扇出：同一查询同时发到多台服务器"""
        t0 = time.perf_counter()

        tasks = [
            self._call_tool(server, tool, {"query": query})
            for server, tool in server_tools
        ]
        results = await asyncio.gather(*tasks)

        step_logs = []
        aggregated = {}
        for (server, tool), result in zip(server_tools, results):
            step_logs.append({
                "server": server,
                "tool": tool,
                "success": result.get("success", False),
                "output": result.get("data", {}),
                "error": result.get("error"),
            })
            if result.get("success"):
                aggregated[server] = result["data"]

        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        return PipelineResult(
            pattern="parallel_fanout",
            steps=step_logs,
            merged_output=aggregated,
            elapsed_ms=elapsed,
        )

    # ── P3: Cross-Reference Verification ──

    async def cross_reference(self, claim: str,
                               server_specs: List[dict]) -> PipelineResult:
        """交叉验证：用多个源确认/反驳一个主张

        server_specs: [{"server": "arxiv", "tool": "search_papers", "params": {...}}, ...]
        """
        t0 = time.perf_counter()
        tasks = [
            self._call_tool(s["server"], s["tool"], s.get("params", {"query": claim}))
            for s in server_specs
        ]
        results = await asyncio.gather(*tasks)

        confirmations = 0
        contradictions = 0
        step_logs = []

        for spec, result in zip(server_specs, results):
            data = result.get("data", {})
            success = result.get("success", False)

            # 简化判断：非空输出 = 确认
            has_data = bool(data and (
                data.get("papers") or data.get("articles") or data.get("results")
            ))
            if success and has_data:
                confirmations += 1
                step_logs.append({"server": spec["server"], "verdict": "confirmed",
                                  "evidence": str(data)[:100]})
            else:
                contradictions += 1
                step_logs.append({"server": spec["server"], "verdict": "contradicted",
                                  "error": result.get("error")})

        # 信心评分
        total = len(server_specs)
        if confirmations >= 2 and contradictions == 0:
            confidence = 0.9
        elif confirmations >= 1:
            confidence = 0.6
        else:
            confidence = 0.2

        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        return PipelineResult(
            pattern="cross_reference",
            steps=step_logs,
            cross_ref_confidence=round(confidence, 2),
            elapsed_ms=elapsed,
        )

    # ── P4: Iterative Refinement ──

    async def iterative_refine(self, initial_query: str,
                                server_tools: List[Tuple[str, str]],
                                max_iterations: int = 5,
                                min_gain: float = 0.1) -> PipelineResult:
        """迭代精炼：反复跨服务器查询直到收敛或超限"""
        t0 = time.perf_counter()
        query = initial_query
        step_logs = []
        prev_insights = 0

        for iteration in range(max_iterations):
            # 并发查询
            tasks = [
                self._call_tool(server, tool, {"query": query})
                for server, tool in server_tools
            ]
            results = await asyncio.gather(*tasks)

            total_results = 0
            for (server, _), result in zip(server_tools, results):
                data = result.get("data", {})
                n_results = len(data.get("papers", data.get("articles", data.get("results", []))))
                total_results += n_results

                step_logs.append({
                    "iteration": iteration + 1,
                    "server": server,
                    "query": query,
                    "n_results": n_results,
                    "success": result.get("success", False),
                })

            # 信息增益
            gain = total_results - prev_insights
            prev_insights = total_results

            if iteration > 0 and gain < min_gain * total_results:
                # 收敛
                break

            # 精炼查询（模拟LLM驱动的查询优化）
            if total_results > 5:
                query = f"{query} (refined, iteration {iteration + 1})"
            elif total_results == 0:
                # 没有结果则扩大搜索
                query = f"{query} OR alternative approaches"

        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        return PipelineResult(
            pattern="iterative_refine",
            steps=step_logs,
            iterations=iteration + 1,
            merged_output={"final_query": query, "total_insights": prev_insights},
            elapsed_ms=elapsed,
        )


# ═══════════════════════════════════════════════
# 演示 & CLI
# ═══════════════════════════════════════════════

async def demo_all():
    """演示全部四种模式"""
    orch = MCPOrchestrator()

    print(f"{'='*60}")
    print("MCP Gateway 编排引擎演示")
    print(f"基于 MCP in the Wild (Dogan, 2026) 五种组合模式")
    print(f"{'='*60}\n")

    # P1: Sequential Pipeline
    print("📌 P1: Sequential Pipeline (3步链式调用)")
    result = await orch.sequential_pipeline([
        PipeStep("arxiv", "search_papers", {"query": "AI in mental health"}),
        PipeStep("memory", "create_entities", {"entities": []}),
        PipeStep("memory", "read_graph"),
    ])
    print(f"   步骤: {len(result.steps)} | 耗时: {result.elapsed_ms}ms")
    if result.error:
        print(f"   ❌ {result.error}\n")
    else:
        print(f"   ✅ 成功 | 最后输出: {str(result.merged_output)[:80]}...\n")

    # P2: Parallel Fan-Out
    print("📌 P2: Parallel Fan-Out (3服务器并发)")
    result = await orch.parallel_fanout("machine learning", [
        ("arxiv", "search_papers"),
        ("pubmed", "pubmed_search"),
        ("firecrawl", "search"),
    ])
    print(f"   并发查询: {len(result.steps)} | 耗时: {result.elapsed_ms}ms")
    successes = sum(1 for s in result.steps if s["success"])
    print(f"   成功: {successes}/{len(result.steps)}\n")

    # P3: Cross-Reference
    print("📌 P3: Cross-Reference Verification (三角测绘)")
    result = await orch.cross_reference("deep learning clinical applications", [
        {"server": "arxiv", "tool": "search_papers", "params": {"query": "deep learning clinical"}},
        {"server": "pubmed", "tool": "pubmed_search", "params": {"query": "deep learning clinical"}},
        {"server": "firecrawl", "tool": "search", "params": {"query": "deep learning clinical"}},
    ])
    print(f"   信心: {result.cross_ref_confidence} | 耗时: {result.elapsed_ms}ms")
    confirmations = sum(1 for s in result.steps if s.get("verdict") == "confirmed")
    print(f"   确认: {confirmations}/{len(result.steps)}\n")

    # P4: Iterative Refinement
    print("📌 P4: Iterative Refinement (收敛控制)")
    result = await orch.iterative_refine("MCP multi-server orchestration", [
        ("arxiv", "search_papers"),
        ("firecrawl", "search"),
    ])
    print(f"   迭代: {result.iterations} | 耗时: {result.elapsed_ms}ms")
    total_results = sum(s.get("n_results", 0) for s in result.steps)
    print(f"   总结果: {total_results}\n")

    print(f"{'='*60}")
    print("✅ 四种模式全部演示完成")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="MCP Gateway 编排引擎")
    parser.add_argument("--demo", choices=["all", "sequential", "parallel", "crossref", "iterative"],
                        default="all", help="演示模式")

    args = parser.parse_args()
    asyncio.run(demo_all())


if __name__ == "__main__":
    main()
