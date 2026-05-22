#!/usr/bin/env python3
"""
ModernBERT-base 全层扫描 v2 — 层信息质量热力图 & ITA 推荐层
==========================================================
韩信黑客组织-虎贲组(白砚秋)

对 answerdotai/ModernBERT-base 的 22 个 Transformer 层逐一提取 [CLS] 隐状态，
使用 15 个 Python 函数（从简单到复杂）作为探针，分析每层编码代码语义的能力。

核心改进 v2:
  - 使用 raw / unnormalized 隐状态（ModernBERT 不同层差异在 magnitude/方向）
  - 分别用 [CLS] 和函数名 token 均值
  - 对比 token-level 差异而非仅有 [CLS]
  - 加入层间嵌入变化检测：L2 变化率、方向变化
"""

import torch
import torch.nn.functional as F
import numpy as np
import gc, os, sys, json
from collections import defaultdict
from typing import List, Tuple, Dict

import warnings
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
    dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    device_map="auto" if DEVICE == "cuda" else None,
)
if DEVICE == "cpu":
    model = model.to(DEVICE)
model.eval()
print(f"[INFO] Model loaded: {MODEL_NAME}, {model.config.num_hidden_layers} layers")
NUM_LAYERS = model.config.num_hidden_layers  # 22
HIDDEN_DIM = model.config.hidden_size  # 768

# ──────────────────────────────────────────────────
# 1. 探针函数集（15 个 Python 函数）
# ──────────────────────────────────────────────────
FUNCTIONS = [
    ("factorial_recursive", """def factorial_recursive(n):
    if n <= 1:
        return 1
    return n * factorial_recursive(n - 1)
"""),
    ("factorial_iterative", """def factorial_iterative(n):
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result
"""),
    ("factorial_reduce", """from functools import reduce
def factorial_reduce(n):
    return reduce(lambda x, y: x * y, range(1, n + 1), 1)
"""),
    ("fibonacci_recursive", """def fibonacci_recursive(n):
    if n <= 1:
        return n
    return fibonacci_recursive(n-1) + fibonacci_recursive(n-2)
"""),
    ("fibonacci_iterative", """def fibonacci_iterative(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
"""),
    ("quicksort", """def quicksort(arr):
    if len(arr) <= 1:
        return arr
    pivot = arr[0]
    left = [x for x in arr[1:] if x <= pivot]
    right = [x for x in arr[1:] if x > pivot]
    return quicksort(left) + [pivot] + quicksort(right)
"""),
    ("bubblesort", """def bubblesort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(0, n-i-1):
            if arr[j] > arr[j+1]:
                arr[j], arr[j+1] = arr[j+1], arr[j]
    return arr
"""),
    ("mergesort", """def mergesort(arr):
    if len(arr) <= 1:
        return arr
    mid = len(arr) // 2
    left = mergesort(arr[:mid])
    right = mergesort(arr[mid:])
    result = []; i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i]); i += 1
        else:
            result.append(right[j]); j += 1
    result.extend(left[i:]); result.extend(right[j:])
    return result
"""),
    ("binary_search", """def binary_search(arr, target):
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
    ("linear_search", """def linear_search(arr, target):
    for i, val in enumerate(arr):
        if val == target:
            return i
    return -1
"""),
    ("Stack", """class Stack:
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
    ("Queue", """class Queue:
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
    ("is_palindrome", """def is_palindrome(s):
    s = s.lower().replace(' ', '')
    return s == s[::-1]
"""),
    ("reverse_string", """def reverse_string(s):
    return s[::-1]
"""),
    ("nqueens", """def nqueens(n):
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
# 算法族定义
# ──────────────────────────────────────────────────
ALGORITHM_FAMILIES = {
    "factorial": [0, 1, 2],
    "fibonacci": [3, 4],
    "sorting":   [5, 6, 7],
    "search":    [8, 9],
    "datastruct":[10, 11],
    "string":    [12, 13],
    "complex":   [14],
}

# ──────────────────────────────────────────────────
# 2. Hook 注册 & 多表示提取
# ──────────────────────────────────────────────────
class ActivationCollector:
    """Collect multi-representation per layer: [CLS], mean, max, etc."""
    
    def __init__(self, model, num_layers):
        self.num_layers = num_layers
        self.activations = defaultdict(lambda: defaultdict(list))
        # {layer_idx: {rep_type: [vec_tensors]}}
        
        self.hooks = []
        self.layers_container = None
        
        # Find layers container
        if hasattr(model, 'encoder') and hasattr(model.encoder, 'layer'):
            self.layers_container = model.encoder.layer
        elif hasattr(model, 'model') and hasattr(model.model, 'layers'):
            self.layers_container = model.model.layers
        else:
            for name, mod in model.named_modules():
                if isinstance(mod, torch.nn.ModuleList) and len(list(mod.children())) == num_layers:
                    self.layers_container = mod
                    break
            if self.layers_container is None:
                raise RuntimeError(f"Cannot find layer list")
        
        print(f"[INFO] Layers container: {type(self.layers_container).__name__}")
        
        for i, layer in enumerate(self.layers_container):
            hook = layer.register_forward_hook(self._make_hook(i))
            self.hooks.append(hook)
    
    def _make_hook(self, layer_idx):
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                hidden = output[0]  # (batch, seq_len, hidden)
            else:
                hidden = output
            
            h = hidden[0].detach().cpu().float()  # (seq_len, hidden)
            
            # [CLS] token
            cls_vec = h[0]
            
            # Mean pooling
            mean_vec = h.mean(dim=0)
            
            # Max pooling
            max_vec = h.max(dim=0).values
            
            # Token-wise variance (information richness)
            token_var = h.var(dim=0).mean().item()
            
            self.activations[layer_idx]['cls'].append(cls_vec)
            self.activations[layer_idx]['mean'].append(mean_vec)
            self.activations[layer_idx]['max'].append(max_vec)
            self.activations[layer_idx]['token_var'].append(token_var)
        
        return hook_fn
    
    def clear(self):
        self.activations.clear()
    
    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


def extract_all_activations(model, tokenizer, funcs, max_length=256):
    """提取所有函数在各层的多表示激活"""
    collector = ActivationCollector(model, NUM_LAYERS)
    
    for idx, (name, code) in enumerate(funcs):
        prompt = f"{code}\n# End of function"
        inputs = tokenizer(
            prompt, return_tensors="pt",
            truncation=True, max_length=max_length,
            padding="max_length",
        ).to(DEVICE)
        
        with torch.no_grad():
            _ = model(**inputs)
        
        if (idx + 1) % 5 == 0:
            print(f"  [{idx+1}/{len(funcs)}]")
    
    # Organize results
    results = {}
    for layer_idx in range(NUM_LAYERS):
        results[layer_idx] = {}
        for rep_type in ['cls', 'mean', 'max']:
            stack = torch.stack(collector.activations[layer_idx][rep_type])
            results[layer_idx][rep_type] = stack  # (num_funcs, hidden_dim)
        results[layer_idx]['token_var'] = np.array(collector.activations[layer_idx]['token_var'])
    
    collector.remove_hooks()
    return results


# ──────────────────────────────────────────────────
# 3. 指标计算
# ──────────────────────────────────────────────────
def analyze_layer(hidden_states: torch.Tensor) -> Dict:
    """对一个表示矩阵进行全面分析"""
    n = hidden_states.shape[0]
    normed = F.normalize(hidden_states, p=2, dim=1)
    sim = (normed @ normed.T).cpu().numpy()
    
    # ─── 3a. 相似度统计 ───
    triu = sim[np.triu_indices(n, k=1)]
    mean_sim = float(np.mean(triu))
    std_sim = float(np.std(triu))
    min_sim = float(np.min(triu))
    max_sim = float(np.max(triu))
    sim_range = max_sim - min_sim
    
    # ─── 3b. 同族 vs 跨族相似度 ───
    intra_vals = []
    inter_vals = []
    all_indices = set(range(n))
    
    for fam_name, indices in ALGORITHM_FAMILIES.items():
        idx_set = set(indices)
        others = list(all_indices - idx_set)
        idx_list = list(idx_set)
        
        for i in idx_list:
            for j in idx_list:
                if i != j:
                    intra_vals.append(sim[i, j])
            for j in others:
                inter_vals.append(sim[i, j])
    
    intra_mean = float(np.mean(intra_vals)) if intra_vals else 0.0
    inter_mean = float(np.mean(inter_vals)) if inter_vals else 0.0
    intra_std = float(np.std(intra_vals)) if intra_vals else 0.0
    inter_std = float(np.std(inter_vals)) if inter_vals else 0.0
    discriminability = intra_mean - inter_mean
    
    # ─── 3c. 各家族的 discriminability ───
    fam_disc = {}
    for fam_name, indices in ALGORITHM_FAMILIES.items():
        if len(indices) < 2:
            fam_disc[fam_name] = 0.0
            continue
        idx_set = set(indices)
        others = list(all_indices - idx_set)
        f_intra = []
        f_inter = []
        for i in indices:
            for j in indices:
                if i != j:
                    f_intra.append(sim[i, j])
            for j in others:
                f_inter.append(sim[i, j])
        f_i_mean = np.mean(f_intra) if f_intra else 0
        f_e_mean = np.mean(f_inter) if f_inter else 0
        fam_disc[fam_name] = float(f_i_mean - f_e_mean)
    
    # ─── 3d. Silhouette score (基于 1-sim 距离) ───
    from sklearn.metrics import silhouette_score, davies_bouldin_score
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    
    labels = np.full(n, -1)
    for fam_name, indices in ALGORITHM_FAMILIES.items():
        for idx in indices:
            labels[idx] = list(ALGORITHM_FAMILIES.keys()).index(fam_name)
    
    # Filter singletons
    valid = np.ones(n, dtype=bool)
    for fam_name, indices in ALGORITHM_FAMILIES.items():
        if len(indices) < 2:
            for idx in indices:
                valid[idx] = False
    
    sil = float('nan')
    db = float('nan')
    if valid.sum() >= 2 and len(np.unique(labels[valid])) > 1:
        sil = float(silhouette_score(dist[np.ix_(valid, valid)], labels[valid], metric='precomputed'))
        db = float(davies_bouldin_score(dist[np.ix_(valid, valid)], labels[valid]))
    
    # ─── 3e. 信息熵（相似度分布） ───
    entropy = -np.sum(triu * np.log(triu + 1e-12)) / np.log(len(triu)) if len(triu) > 0 else 0.0
    
    return {
        'mean_sim': mean_sim,
        'std_sim': std_sim,
        'sim_range': sim_range,
        'intra_mean': intra_mean,
        'inter_mean': inter_mean,
        'intra_std': intra_std,
        'inter_std': inter_std,
        'discriminability': discriminability,
        'silhouette': sil,
        'davies_bouldin': db,
        'entropy': float(entropy),
        'fam_disc': fam_disc,
    }


def compute_layer_change_metrics(all_results: Dict) -> Dict:
    """计算层间的变化幅度（L2 范数变化、角度变化）"""
    changes = {}
    for rep_type in ['cls', 'mean']:
        # Get [CLS] vectors: shape (num_layers, num_funcs, hidden)
        vecs = torch.stack([all_results[l][rep_type] for l in range(NUM_LAYERS)])
        
        # L2 norm change: ||h_{l+1} - h_l||^2 per function
        l2_changes = (vecs[1:] - vecs[:-1]).norm(dim=2).mean(dim=1).numpy()
        
        # Angular change: cosine distance between consecutive layers
        normed = F.normalize(vecs, p=2, dim=2)
        cos_sim = (normed[:-1] * normed[1:]).sum(dim=2)
        cos_dist = (1.0 - cos_sim).mean(dim=1).numpy()
        
        changes[rep_type] = {
            'l2_change': l2_changes.tolist(),
            'cosine_distance': cos_dist.tolist(),
        }
    return changes


# ──────────────────────────────────────────────────
# 4. PCA 分析
# ──────────────────────────────────────────────────
def pca_analysis(all_results: Dict) -> Dict:
    """PCA 分析，找出最佳可视分离层"""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    
    pca_metrics = {}
    for layer_idx in range(NUM_LAYERS):
        h = all_results[layer_idx]['cls'].numpy()
        scaler = StandardScaler()
        h_scaled = scaler.fit_transform(h)
        
        pca = PCA(n_components=2)
        pca.fit(h_scaled)
        
        ev_ratio = pca.explained_variance_ratio_
        pca_metrics[layer_idx] = {
            'explained_var_2d': float(ev_ratio.sum()),
            'ev_1': float(ev_ratio[0]),
            'ev_2': float(ev_ratio[1]) if len(ev_ratio) > 1 else 0.0,
        }
    return pca_metrics


# ──────────────────────────────────────────────────
# 5. 主流程
# ──────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("ModernBERT-base FULL LAYER SCAN v2")
    print("=" * 60)
    
    # ─── Phase 1: Extract ───
    print("\n[1/4] Extracting layer activations...")
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    
    all_hidden = extract_all_activations(model, tokenizer, FUNCTIONS)
    print(f"[OK] {len(all_hidden)} layers")
    
    # ─── Phase 2: Analyze each representation type ───
    print("\n[2/4] Analyzing per-layer metrics...")
    
    metrics_cls = {}
    metrics_mean = {}
    metrics_max = {}
    
    for layer_idx in range(NUM_LAYERS):
        metrics_cls[layer_idx] = analyze_layer(all_hidden[layer_idx]['cls'])
        metrics_mean[layer_idx] = analyze_layer(all_hidden[layer_idx]['mean'])
        metrics_max[layer_idx] = analyze_layer(all_hidden[layer_idx]['max'])
    
    # ─── Phase 3: Layer change dynamics ───
    print("\n[3/4] Layer change dynamics...")
    changes = compute_layer_change_metrics(all_hidden)
    
    # ─── Phase 4: PCA ───
    print("\n[4/4] PCA analysis...")
    pca_metrics = pca_analysis(all_hidden)
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # OUTPUT: 热力图数据表
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n" + "=" * 60)
    print("█ LAYER QUALITY HEATMAP (CLS representation)")
    print("=" * 60)
    
    header = (f"{'L':>3} | {'Intra':>7} | {'Inter':>7} | {'Disc':>8} | "
              f"{'Silh':>7} | {'DB':>7} | {'Entr':>7} | {'SimR':>7} | "
              f"{'PCA2':>7}")
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)
    
    for li in range(NUM_LAYERS):
        m = metrics_cls[li]
        p = pca_metrics[li]
        print(f"{li:>3} | {m['intra_mean']:>7.4f} | {m['inter_mean']:>7.4f} | "
              f"{m['discriminability']:>+8.5f} | {m['silhouette']:>7.4f} | "
              f"{m['davies_bouldin']:>7.4f} | {m['entropy']:>7.4f} | "
              f"{m['sim_range']:>7.4f} | {p['explained_var_2d']:>7.4f}")
    print(sep)
    
    # ─── Family-level discriminability heatmap ───
    print("\n" + "=" * 60)
    print("█ FAMILY-LEVEL DISCRIMINABILITY HEATMAP (CLS)")
    print("█   (positive = family members more similar than cross-family)")
    print("=" * 60)
    
    fam_names = list(ALGORITHM_FAMILIES.keys())
    hdr = f"{'Layer':>5}" + "".join([f" | {fn:<12}" for fn in fam_names])
    sepline = "-" * len(hdr)
    print(sepline)
    print(hdr)
    print(sepline)
    
    for li in range(NUM_LAYERS):
        fd = metrics_cls[li]['fam_disc']
        row = f"{li:>5}"
        for fn in fam_names:
            val = fd.get(fn, 0.0)
            if val > 0.01:
                row += f" | {val:>+12.4f}"
            elif val >= 0:
                row += f" | {val:>+12.4f}"
            else:
                row += f" | {val:>+12.4f}"
        print(row)
    print(sepline)
    
    # ─── PCA ranking ───
    print("\n" + "=" * 60)
    print("█ PCA EXPLAINED VARIANCE RANKING (2 components)")
    print("=" * 60)
    pca_ranked = sorted([(li, pca_metrics[li]['explained_var_2d']) for li in range(NUM_LAYERS)],
                        key=lambda x: x[1], reverse=True)
    for rank, (li, ev) in enumerate(pca_ranked, 1):
        m = metrics_cls[li]
        print(f"  #{rank:>2} Layer {li:>2}  PCA2={ev:.4f}  "
              f"Disc={m['discriminability']:+.5f}  Intra={m['intra_mean']:.4f}  "
              f"Silh={m['silhouette']:.4f}")
    
    # ─── Layer change dynamics ───
    print("\n" + "=" * 60)
    print("█ LAYER CHANGE DYNAMICS (CLS-based)")
    print("=" * 60)
    print(f"{'From->To':>8} | {'L2 Change':>10} | {'Cos Dist':>10}")
    print("-" * 35)
    for li in range(NUM_LAYERS - 1):
        print(f"  {li:>2} -> {li+1:<2} | "
              f"{changes['cls']['l2_change'][li]:>10.4f} | "
              f"{changes['cls']['cosine_distance'][li]:>10.4f}")
    
    # ─── Composite ranking ───
    print("\n" + "=" * 60)
    print("█ COMPOSITE RANKING (for ITA extraction)")
    print("=" * 60)
    print("  Formula: 0.25*Disc_norm + 0.20*Intra_norm + 0.20*Silh_norm")
    print("         + 0.15*PCA2 + 0.10*(1-Entropy_norm) + 0.10*SimRange_norm")
    
    # Normalize metrics
    def safe_norm(arr, reverse=False):
        a = np.array(arr, dtype=float)
        # Replace NaN with median
        mask = np.isnan(a)
        if mask.all():
            return np.zeros_like(a)
        a[mask] = np.nanmedian(a[~mask]) if (~mask).sum() > 0 else 0.0
        mn, mx = a.min(), a.max()
        if mx - mn < 1e-10:
            return np.ones_like(a) * 0.5
        n = (a - mn) / (mx - mn)
        if reverse:
            n = 1.0 - n
        return n
    
    disc_vals = [metrics_cls[li]['discriminability'] for li in range(NUM_LAYERS)]
    intra_vals = [metrics_cls[li]['intra_mean'] for li in range(NUM_LAYERS)]
    silh_vals = [metrics_cls[li]['silhouette'] for li in range(NUM_LAYERS)]
    pca2_vals = [pca_metrics[li]['explained_var_2d'] for li in range(NUM_LAYERS)]
    entr_vals = [metrics_cls[li]['entropy'] for li in range(NUM_LAYERS)]
    simr_vals = [metrics_cls[li]['sim_range'] for li in range(NUM_LAYERS)]
    
    disc_norm = safe_norm(disc_vals, reverse=False)
    intra_norm = safe_norm(intra_vals, reverse=False)
    silh_norm = safe_norm(silh_vals, reverse=False)
    pca2_norm = safe_norm(pca2_vals, reverse=False)
    entr_norm = safe_norm(entr_vals, reverse=True)  # lower entropy = better
    simr_norm = safe_norm(simr_vals, reverse=False)  # higher range = better separability
    
    composite = (
        0.25 * disc_norm + 0.20 * intra_norm + 0.20 * silh_norm +
        0.15 * pca2_norm + 0.10 * entr_norm + 0.10 * simr_norm
    )
    
    ranked = sorted([(li, composite[li]) for li in range(NUM_LAYERS)],
                    key=lambda x: x[1], reverse=True)
    
    print(f"\n{'Rank':>4} | {'Layer':>5} | {'Score':>7} | Disc_n | Intra_n | Silh_n | PCA2_n | Entr_n | SimR_n")
    print("-" * 75)
    for rank, (li, sc) in enumerate(ranked, 1):
        print(f"{rank:>4} | {li:>5} | {sc:>7.4f} | "
              f"{disc_norm[li]:>6.3f} | {intra_norm[li]:>6.3f} | "
              f"{silh_norm[li]:>6.3f} | {pca2_norm[li]:>6.3f} | "
              f"{entr_norm[li]:>6.3f} | {simr_norm[li]:>6.3f}")
    
    # ─── FINAL RECOMMENDATION ───
    print("\n" + "=" * 60)
    print("█ FINAL RECOMMENDATION FOR ITA EXTRACTION")
    print("=" * 60)
    
    best_layer = ranked[0][0]
    top_5 = [li for li, _ in ranked[:5]]
    top_3 = [li for li, _ in ranked[:3]]
    
    print(f"\n  ★ BEST LAYER: Layer {best_layer}")
    print(f"     Score: {ranked[0][1]:.4f}")
    print(f"     Discriminability: {metrics_cls[best_layer]['discriminability']:+.4f}")
    print(f"     Intra-class sim:  {metrics_cls[best_layer]['intra_mean']:.4f}")
    print(f"     Silhouette:       {metrics_cls[best_layer]['silhouette']:.4f}")
    print(f"     PCA variance (2D): {pca_metrics[best_layer]['explained_var_2d']:.4f}")
    
    print(f"\n  TOP-5 Layers: {top_5}")
    print(f"  Recommended extraction range: Layer {min(top_3)} - {max(top_3)}")
    
    # ─── Compare CLS vs Mean vs Max ───
    print("\n─── Cross-representation comparison (top layers) ───")
    for rep_name, metrics_dict in [("CLS", metrics_cls), ("MEAN", metrics_mean), ("MAX", metrics_max)]:
        disc_by_rep = [metrics_dict[li]['discriminability'] for li in range(NUM_LAYERS)]
        best_disc_li = int(np.argmax(disc_by_rep))
        print(f"  {rep_name:4s}: best disc@{best_disc_li:>2} = {disc_by_rep[best_disc_li]:+.4f}")
    
    # ─── Save all results ───
    output = {
        "model": MODEL_NAME,
        "num_layers": NUM_LAYERS,
        "num_functions": NUM_FUNCS,
        "recommended_layer": int(best_layer),
        "recommended_range": [int(min(top_3)), int(max(top_3))],
        "top_5_layers": [int(li) for li in top_5],
        "composite_scores": [(int(li), round(float(sc), 6)) for li, sc in ranked],
        "pca_ranking": [(int(li), round(float(ev), 6)) for li, ev in pca_ranked],
        "layer_metrics": {
            str(li): {
                "cls": {k: v for k, v in metrics_cls[li].items() if k != "fam_disc"},
                "fam_disc": metrics_cls[li]["fam_disc"],
                "pca": pca_metrics[li],
            }
            for li in range(NUM_LAYERS)
        },
        "layer_changes": changes,
    }
    
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "layer_scan_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n[SAVED] Results -> {out_path}")
    
    print("\n" + "=" * 60)
    print("[DONE]")
    print("=" * 60)


if __name__ == "__main__":
    main()
