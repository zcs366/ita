#!/usr/bin/env python3
"""
ModernBERT-base 全层扫描 — 层信息质量热力图 & ITA 推荐层
==========================================================
韩信黑客组织-虎贲组(白砚秋)

对 answerdotai/ModernBERT-base 的 22 个 Transformer 层逐一提取 [CLS] 隐状态，
使用 15 个 Python 函数（从简单到复杂）作为探针，分析每层编码代码语义的能力。

指标：
  (a) 代码间余弦相似度分布  — 同算法 intra-sim, 跨算法 inter-sim
  (b) 同算法不同写法的聚类紧密度 — silhouette score
  (c) PCA 降维可视化数据
=> 输出层号×指标矩阵 + 推荐层号
"""

import torch
import torch.nn.functional as F
import numpy as np
import gc, os, sys, json, textwrap, warnings, math
from collections import defaultdict
from typing import List, Tuple, Dict, Optional

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ──────────────────────────────────────────────────
# 0. 设备 & 模型
# ──────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Device: {DEVICE}")

from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "answerdotai/ModernBERT-base"

print("[INFO] Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print("[INFO] Loading model...")
model = AutoModel.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    device_map="auto" if DEVICE == "cuda" else None,
)
if DEVICE == "cpu":
    model = model.to(DEVICE)
model.eval()
print(f"[INFO] Model loaded: {MODEL_NAME}, {model.config.num_hidden_layers} layers")
NUM_LAYERS = model.config.num_hidden_layers  # 22

# ──────────────────────────────────────────────────
# 1. 探针函数集（15 个 Python 函数）
# ──────────────────────────────────────────────────
FUNCTIONS = [
    # === 简单 (factorial 不同写法) ===
    ("factorial_recursive", """
def factorial_recursive(n):
    if n <= 1:
        return 1
    return n * factorial_recursive(n - 1)
"""),
    ("factorial_iterative", """
def factorial_iterative(n):
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result
"""),
    ("factorial_reduce", """
from functools import reduce
def factorial_reduce(n):
    return reduce(lambda x, y: x * y, range(1, n + 1), 1)
"""),
    # === 斐波那契 (不同写法) ===
    ("fibonacci_recursive", """
def fibonacci_recursive(n):
    if n <= 1:
        return n
    return fibonacci_recursive(n-1) + fibonacci_recursive(n-2)
"""),
    ("fibonacci_iterative", """
def fibonacci_iterative(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
"""),
    # === 排序算法 ===
    ("quicksort", """
def quicksort(arr):
    if len(arr) <= 1:
        return arr
    pivot = arr[0]
    left = [x for x in arr[1:] if x <= pivot]
    right = [x for x in arr[1:] if x > pivot]
    return quicksort(left) + [pivot] + quicksort(right)
"""),
    ("bubblesort", """
def bubblesort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(0, n-i-1):
            if arr[j] > arr[j+1]:
                arr[j], arr[j+1] = arr[j+1], arr[j]
    return arr
"""),
    ("mergesort", """
def mergesort(arr):
    if len(arr) <= 1:
        return arr
    mid = len(arr) // 2
    left = mergesort(arr[:mid])
    right = mergesort(arr[mid:])
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i]); i += 1
        else:
            result.append(right[j]); j += 1
    result.extend(left[i:]); result.extend(right[j:])
    return result
"""),
    # === 搜索算法 ===
    ("binary_search", """
def binary_search(arr, target):
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1
"""),
    ("linear_search", """
def linear_search(arr, target):
    for i, val in enumerate(arr):
        if val == target:
            return i
    return -1
"""),
    # === 数据结构操作 ===
    ("stack_impl", """
class Stack:
    def __init__(self):
        self.items = []
    def push(self, item):
        self.items.append(item)
    def pop(self):
        return self.items.pop() if self.items else None
    def peek(self):
        return self.items[-1] if self.items else None
    def is_empty(self):
        return len(self.items) == 0
"""),
    ("queue_impl", """
class Queue:
    def __init__(self):
        self.items = []
    def enqueue(self, item):
        self.items.append(item)
    def dequeue(self):
        return self.items.pop(0) if self.items else None
    def front(self):
        return self.items[0] if self.items else None
    def is_empty(self):
        return len(self.items) == 0
"""),
    # === 字符串处理 ===
    ("is_palindrome", """
def is_palindrome(s):
    s = s.lower().replace(' ', '')
    return s == s[::-1]
"""),
    ("reverse_string", """
def reverse_string(s):
    return s[::-1]
"""),
    # === 复杂 (递归 + 多分支) ===
    ("nqueens", """
def nqueens(n):
    def is_safe(board, row, col):
        for i in range(row):
            if board[i] == col or abs(board[i]-col) == row-i:
                return False
        return True
    def solve(board, row):
        if row == n:
            return [board[:]]
        solutions = []
        for col in range(n):
            if is_safe(board, row, col):
                board[row] = col
                solutions.extend(solve(board, row+1))
        return solutions
    return solve([0]*n, 0)
"""),
]

FUNC_NAMES = [f[0] for f in FUNCTIONS]
NUM_FUNCS = len(FUNCTIONS)
print(f"[INFO] Loaded {NUM_FUNCS} probe functions")

# ──────────────────────────────────────────────────
# 2. 定义算法族（用于计算 intra/inter class similarity）
# ──────────────────────────────────────────────────
ALGORITHM_FAMILIES = {
    "factorial": [0, 1, 2],      # recursive, iterative, reduce
    "fibonacci": [3, 4],          # recursive, iterative
    "sorting":   [5, 6, 7],       # quicksort, bubblesort, mergesort
    "search":    [8, 9],          # binary_search, linear_search
    "datastruct":[10, 11],        # stack, queue
    "string":    [12, 13],        # is_palindrome, reverse_string
    "complex":   [14],            # nqueens
}

# ──────────────────────────────────────────────────
# 3. Hook 注册 & 前向传播
# ──────────────────────────────────────────────────
class LayerActivations:
    """注册 forward hook 收集每层 [CLS] 隐状态"""
    def __init__(self, model, num_layers: int):
        self.num_layers = num_layers
        self.activations = {}  # layer_idx -> list of [CLS] vectors
        
        self.hooks = []
        # ModernBERT uses 'encoder.layer' or 'model.layers' — detect
        self.layer_module_name = None
        for name, _ in model.named_modules():
            if 'layers' in name and name.endswith('layers'):
                self.layer_module_name = name
                break
            if 'encoder' in name and name.endswith('encoder'):
                # Check children for layer list
                pass
        
        # Try to find the layers container
        if hasattr(model, 'encoder') and hasattr(model.encoder, 'layer'):
            self.layers_container = model.encoder.layer
            self.accessor = 'encoder.layer'
        elif hasattr(model, 'model') and hasattr(model.model, 'layers'):
            self.layers_container = model.model.layers
            self.accessor = 'model.layers'
        elif hasattr(model, 'transformer') and hasattr(model.transformer, 'layer'):
            self.layers_container = model.transformer.layer
            self.accessor = 'transformer.layer'
        else:
            # Search dynamically
            self.layers_container = None
            for name, mod in model.named_modules():
                if isinstance(mod, torch.nn.ModuleList) and len(list(mod.children())) == num_layers:
                    self.layers_container = mod
                    self.accessor = name
                    break
            if self.layers_container is None:
                raise RuntimeError(f"Could not find layer list in model (need {num_layers} children)")
        
        print(f"[INFO] Found layers container at: {self.accessor}")
        
        # Register hook on each layer
        for i, layer in enumerate(self.layers_container):
            hook = layer.register_forward_hook(self._make_hook_fn(i))
            self.hooks.append(hook)
    
    def _make_hook_fn(self, layer_idx: int):
        def hook_fn(module, input, output):
            # output is a tuple (hidden_states, ...) or just hidden_states
            if isinstance(output, tuple):
                hidden = output[0]
            else:
                hidden = output
            # Take [CLS] token (batch=1, seq_len, hidden)
            cls_vec = hidden[0, 0, :].detach().cpu().float()
            if layer_idx not in self.activations:
                self.activations[layer_idx] = []
            self.activations[layer_idx].append(cls_vec)
        return hook_fn
    
    def clear(self):
        self.activations.clear()
    
    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

def extract_activations(model, tokenizer, funcs: List[Tuple[str, str]], 
                         max_length: int = 256) -> Dict[int, torch.Tensor]:
    """
    对每个函数提取所有层的 [CLS] 隐状态
    Returns: {layer_idx: tensor of shape (num_funcs, hidden_dim)}
    """
    collector = LayerActivations(model, NUM_LAYERS)
    
    for idx, (name, code) in enumerate(funcs):
        # Add a header comment to help the model understand it's code
        prompt = f"# Function: {name}\n{code}\n# End of function"
        inputs = tokenizer(
            prompt, 
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding="max_length",
        ).to(DEVICE)
        
        with torch.no_grad():
            _ = model(**inputs)
        
        if (idx + 1) % 5 == 0:
            print(f"  [PROGRESS] Processed {idx+1}/{len(funcs)} functions")
    
    # Stack results per layer
    layer_results = {}
    for layer_idx in range(NUM_LAYERS):
        if layer_idx in collector.activations:
            layer_results[layer_idx] = torch.stack(collector.activations[layer_idx])
            assert layer_results[layer_idx].shape[0] == len(funcs), \
                f"Layer {layer_idx}: expected {len(funcs)} vectors, got {layer_results[layer_idx].shape[0]}"
        else:
            print(f"[WARN] No activations for layer {layer_idx}")
            layer_results[layer_idx] = torch.zeros(len(funcs), model.config.hidden_size)
    
    collector.remove_hooks()
    return layer_results


# ──────────────────────────────────────────────────
# 4. 分析指标
# ──────────────────────────────────────────────────
def compute_similarity_matrix(hidden_states: torch.Tensor) -> np.ndarray:
    """归一化后计算余弦相似度矩阵 (N x N)"""
    normed = F.normalize(hidden_states, p=2, dim=1)
    sim = (normed @ normed.T).cpu().numpy()
    return sim

def compute_intra_inter_similarity(sim_matrix: np.ndarray, 
                                    families: Dict[str, List[int]]) -> Dict:
    """
    计算每个算法族的 intra-class 相似度（内部平均 / 标准差）
    和 inter-class 相似度（与其他族的平均相似度均值）
    """
    results = {}
    all_indices = set(range(sim_matrix.shape[0]))
    
    for fam_name, indices in families.items():
        idx_set = set(indices)
        others = list(all_indices - idx_set)
        idx_list = list(idx_set)
        
        # Intra-class: average of pairwise similarities within family
        intra_values = []
        for i in idx_list:
            for j in idx_list:
                if i != j:
                    intra_values.append(sim_matrix[i, j])
        intra_mean = np.mean(intra_values) if intra_values else 0.0
        intra_std  = np.std(intra_values)  if intra_values else 0.0
        
        # Inter-class: average similarity between family members and everyone else
        inter_values = []
        for i in idx_list:
            for j in others:
                inter_values.append(sim_matrix[i, j])
        inter_mean = np.mean(inter_values) if inter_values else 0.0
        inter_std  = np.std(inter_values)  if inter_values else 0.0
        
        # Discriminability: intra_mean - inter_mean
        disc = intra_mean - inter_mean
        
        results[fam_name] = {
            "intra_mean": intra_mean,
            "intra_std":  intra_std,
            "inter_mean": inter_mean,
            "inter_std":  inter_std,
            "discriminability": disc,
            "n_members": len(indices),
        }
    
    return results

def compute_clustering_metrics(sim_matrix: np.ndarray,
                                families: Dict[str, List[int]]) -> Dict:
    """
    计算整体聚类指标：silhouette score（基于距离矩阵 1-sim）
    """
    from sklearn.metrics import silhouette_score
    
    n = sim_matrix.shape[0]
    dist_matrix = 1.0 - sim_matrix
    np.fill_diagonal(dist_matrix, 0.0)
    
    labels = np.full(n, -1)
    for fam_name, indices in families.items():
        for idx in indices:
            labels[idx] = list(families.keys()).index(fam_name)
    
    # Filter out singletons (need at least 2 per cluster for silhouette)
    valid_mask = np.ones(n, dtype=bool)
    for fam_name, indices in families.items():
        if len(indices) < 2:
            for idx in indices:
                valid_mask[idx] = False
    
    if valid_mask.sum() >= 2 and len(np.unique(labels[valid_mask])) > 1:
        sil_score = silhouette_score(
            dist_matrix[np.ix_(valid_mask, valid_mask)],
            labels[valid_mask],
            metric='precomputed'
        )
    else:
        sil_score = float('nan')
    
    # Also compute: Davies-Bouldin index (smaller = better)
    from sklearn.metrics import davies_bouldin_score
    if valid_mask.sum() >= 2 and len(np.unique(labels[valid_mask])) > 1:
        db_score = davies_bouldin_score(
            dist_matrix[np.ix_(valid_mask, valid_mask)],
            labels[valid_mask]
        )
    else:
        db_score = float('nan')
    
    return {
        "silhouette_score": float(sil_score),
        "davies_bouldin": float(db_score),
    }

def compute_entropy_of_similarities(sim_matrix: np.ndarray) -> float:
    """
    相似度矩阵的信息熵（去除对角线后归一化）
    高熵 = 均匀分布 = 可能噪声大；低熵 = 有清晰结构
    """
    n = sim_matrix.shape[0]
    # Remove diagonal and flatten
    triu_vals = sim_matrix[np.triu_indices(n, k=1)]
    # Normalize to probability distribution
    if triu_vals.sum() == 0:
        return 0.0
    prob = triu_vals / triu_vals.sum()
    entropy = -np.sum(prob * np.log(prob + 1e-12)) / np.log(len(prob))
    return float(entropy)

def compute_mean_similarity(sim_matrix: np.ndarray) -> float:
    """全局平均相似度（去除对角线）"""
    n = sim_matrix.shape[0]
    triu_vals = sim_matrix[np.triu_indices(n, k=1)]
    return float(np.mean(triu_vals))

def compute_variance_of_similarities(sim_matrix: np.ndarray) -> float:
    """相似度方差（衡量区分度）"""
    n = sim_matrix.shape[0]
    triu_vals = sim_matrix[np.triu_indices(n, k=1)]
    return float(np.var(triu_vals))


# ──────────────────────────────────────────────────
# 5. 主流程
# ──────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("ModernBERT-base 全层扫描 — 层信息质量热力图")
    print("=" * 60)
    
    # Step A: Extract activations
    print("\n[PHASE 1] Extracting layer activations...")
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    
    layer_hidden_states = extract_activations(model, tokenizer, FUNCTIONS)
    print(f"[OK] Collected activations for {len(layer_hidden_states)} layers")
    
    # Step B: Compute metrics per layer
    print("\n[PHASE 2] Computing metrics per layer...")
    
    metrics_per_layer = {}
    all_layer_metrics = defaultdict(list)  # metric_name -> list of values
    
    for layer_idx in range(NUM_LAYERS):
        h = layer_hidden_states[layer_idx]  # (15, 768)
        sim = compute_similarity_matrix(h)
        
        family_metrics = compute_intra_inter_similarity(sim, ALGORITHM_FAMILIES)
        clustering = compute_clustering_metrics(sim, ALGORITHM_FAMILIES)
        entropy = compute_entropy_of_similarities(sim)
        mean_sim = compute_mean_similarity(sim)
        var_sim = compute_variance_of_similarities(sim)
        
        # Average discriminability across families
        avg_disc = np.mean([v["discriminability"] for v in family_metrics.values()])
        avg_intra = np.mean([v["intra_mean"] for v in family_metrics.values()])
        avg_inter = np.mean([v["inter_mean"] for v in family_metrics.values()])
        
        metrics = {
            "layer": layer_idx,
            "avg_discriminability": float(avg_disc),
            "avg_intra_sim": float(avg_intra),
            "avg_inter_sim": float(avg_inter),
            "silhouette_score": clustering["silhouette_score"],
            "davies_bouldin": clustering["davies_bouldin"],
            "entropy": entropy,
            "mean_similarity": mean_sim,
            "variance_similarity": var_sim,
        }
        metrics_per_layer[layer_idx] = metrics
        
        for k, v in metrics.items():
            if k != "layer":
                all_layer_metrics[k].append(v)
    
    # Step C: Rank layers by composite score
    print("\n[PHASE 3] Computing composite scores and ranking...")
    
    # Normalize each metric to [0, 1] range (higher = better)
    def normalize(arr, reverse=False):
        arr = np.array(arr)
        min_v, max_v = arr.min(), arr.max()
        if max_v - min_v < 1e-8:
            return np.ones_like(arr) * 0.5
        normalized = (arr - min_v) / (max_v - min_v)
        if reverse:
            normalized = 1.0 - normalized
        return normalized
    
    # For composite: higher is better for:
    #   - avg_discriminability (+)
    #   - avg_intra_sim (+)
    #   - silhouette_score (+)
    #   - variance_similarity (+)
    #   - entropy (-) lower = more structured
    #   - davies_bouldin (-) lower = better
    #   - avg_inter_sim (-) lower = better separation
    
    composite_scores = []
    for layer_idx in range(NUM_LAYERS):
        m = metrics_per_layer[layer_idx]
        score = (
            0.25 * normalize([m["avg_discriminability"]])[0] +
            0.15 * normalize([m["avg_intra_sim"]])[0] +
            0.15 * normalize([m["silhouette_score"]], reverse=False)[0] +
            0.10 * (1.0 - normalize([m["entropy"]])[0]) +  # lower entropy = better
            0.10 * normalize([m["variance_similarity"]])[0] +
            0.15 * (1.0 - normalize([m["avg_inter_sim"]])[0]) +  # lower inter = better
            0.10 * (1.0 - normalize([m["davies_bouldin"]], reverse=False)[0])  # lower DB = better
        )
        composite_scores.append((layer_idx, score))
    
    composite_scores.sort(key=lambda x: x[1], reverse=True)
    
    # Step D: Print results
    print("\n" + "=" * 60)
    print("RESULTS: 层信息质量热力图")
    print("=" * 60)
    
    # Table header
    header = f"{'Layer':>5} | {'Disc':>7} | {'Intra':>7} | {'Inter':>7} | {'Silh':>7} | {'DB':>7} | {'Entr':>7} | {'Var':>7} | {'Score':>7}"
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)
    
    # Print all layers sorted by index
    for layer_idx in range(NUM_LAYERS):
        m = metrics_per_layer[layer_idx]
        # Find composite score
        score = [s for li, s in composite_scores if li == layer_idx][0]
        print(f"{m['layer']:>5} | {m['avg_discriminability']:>7.4f} | "
              f"{m['avg_intra_sim']:>7.4f} | {m['avg_inter_sim']:>7.4f} | "
              f"{m['silhouette_score']:>7.4f} | {m['davies_bouldin']:>7.4f} | "
              f"{m['entropy']:>7.4f} | {m['variance_similarity']:>7.4f} | "
              f"{score:>7.4f}")
    print(sep)
    
    # Top-5 recommendation
    print("\n" + "=" * 60)
    print("TOP-5 RECOMMENDED LAYERS (composite score)")
    print("=" * 60)
    for rank, (layer_idx, score) in enumerate(composite_scores[:5], 1):
        m = metrics_per_layer[layer_idx]
        print(f"  #{rank}  Layer {layer_idx:>2}  Score={score:.4f}  "
              f"Disc={m['avg_discriminability']:.4f}  "
              f"Intra={m['avg_intra_sim']:.4f}  "
              f"Silh={m['silhouette_score']:.4f}")
    
    # Detailed family-level discriminability for top layers
    print("\n" + "=" * 60)
    print("FAMILY-LEVEL DISCRIMINABILITY (top-3 layers)")
    print("=" * 60)
    for rank, (layer_idx, score) in enumerate(composite_scores[:3], 1):
        h = layer_hidden_states[layer_idx]
        sim = compute_similarity_matrix(h)
        family_metrics = compute_intra_inter_similarity(sim, ALGORITHM_FAMILIES)
        print(f"\n  Layer {layer_idx} (Score={score:.4f}):")
        print(f"  {'Family':<15} | {'Intra Mean':>10} | {'Inter Mean':>10} | {'Disc':>8}")
        print(f"  {'-'*15} | {'-'*10} | {'-'*10} | {'-'*8}")
        for fam_name, fm in family_metrics.items():
            disc_str = f"{fm['discriminability']:>+.4f}" if fm['discriminability'] != 0 else "  N/A  "
            print(f"  {fam_name:<15} | {fm['intra_mean']:>10.4f} | {fm['inter_mean']:>10.4f} | {disc_str:>8}")
    
    # Step E: PCA analysis (compute for report)
    print("\n[PHASE 4] PCA analysis...")
    from sklearn.decomposition import PCA
    
    pca_results = {}
    for layer_idx in range(NUM_LAYERS):
        h = layer_hidden_states[layer_idx]
        h_np = h.numpy()
        pca = PCA(n_components=2)
        pca_out = pca.fit_transform(h_np)
        explained_var = pca.explained_variance_ratio_.sum()
        pca_results[layer_idx] = {
            "points": pca_out.tolist(),
            "explained_var": float(explained_var),
        }
    
    # Find layers with best PCA separation
    best_pca_layers = sorted(
        [(li, pca_results[li]["explained_var"]) for li in range(NUM_LAYERS)],
        key=lambda x: x[1], reverse=True
    )[:5]
    
    print("\n[PCA] Top-5 layers by explained variance ratio (PCA 2D):")
    for rank, (layer_idx, evar) in enumerate(best_pca_layers, 1):
        print(f"  #{rank}  Layer {layer_idx:>2}  Explained Var={evar:.4f}")
    
    # Step F: Final recommendation
    print("\n" + "=" * 60)
    print("FINAL RECOMMENDATION")
    print("=" * 60)
    
    # Blend composite score with PCA explained variance
    blended = []
    for layer_idx in range(NUM_LAYERS):
        comp_score = [s for li, s in composite_scores if li == layer_idx][0]
        pca_evar = pca_results[layer_idx]["explained_var"]
        blended_score = 0.7 * comp_score + 0.3 * pca_evar
        blended.append((layer_idx, blended_score))
    blended.sort(key=lambda x: x[1], reverse=True)
    
    print("\n  Blended ranking (70% composite + 30% PCA variance):")
    for rank, (layer_idx, bscore) in enumerate(blended[:5], 1):
        comp = [s for li, s in composite_scores if li == layer_idx][0]
        pca_evar = pca_results[layer_idx]["explained_var"]
        print(f"  #{rank}  Layer {layer_idx:>2}  Blended={bscore:.4f}  "
              f"(Comp={comp:.4f}, PCA={pca_evar:.4f})")
    
    best_ita_layer = blended[0][0]
    print(f"\n  ★ BEST LAYER FOR ITA: Layer {best_ita_layer}")
    print(f"    理由: 最高综合评分（代码间高判别力 + 族内高聚类 + PCA低维可分离性）")
    
    # Also recommend a range
    top_3_layers = [li for li, _ in blended[:3]]
    print(f"    推荐提取范围: Layer {min(top_3_layers)}-{max(top_3_layers)}")
    print(f"    候选层: {sorted(top_3_layers)}")
    
    # Step G: Save structured results
    output = {
        "model": MODEL_NAME,
        "num_layers": NUM_LAYERS,
        "num_functions": NUM_FUNCS,
        "metrics_per_layer": {str(k): v for k, v in metrics_per_layer.items()},
        "composite_scores": [(li, round(s, 6)) for li, s in composite_scores],
        "blended_scores": [(li, round(bs, 6)) for li, bs in blended],
        "recommended_layer": int(best_ita_layer),
        "recommended_range": [int(min(top_3_layers)), int(max(top_3_layers))],
        "top_layers": [int(li) for li, _ in blended[:5]],
    }
    
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "layer_scan_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n[SAVED] Results to {out_path}")
    
    print("\n" + "=" * 60)
    print("DONE.")
    print("=" * 60)


if __name__ == "__main__":
    main()
