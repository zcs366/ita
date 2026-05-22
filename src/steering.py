"""
ITA Steering Agent — 代码隐空间的语义操控引擎

API 参考：IBM activation-steering library (ICLR 2025)
    https://github.com/IBM/activation-steering
    extract_vector() — DiM / PCA Pairwise
    steer() — 隐空间向量加法

与 IBM 库的关键区别：
    IBM 版：从 HF 模型前向传播中hook激活值
    ITA 版：从 ITAEncoder 输出的 latent.continuous（已是对齐的语义空间）

管线位置：
    Code → [Encoder] → Latent → [Steering Agent] → Modified Latent → [Decoder] → Code
                                        ↑
                                  extract_vector() 从正反代码样本提取

用法：
    from src.steering import SteeringAgent
    agent = SteeringAgent(encoder)
    
    # 提取"更高效"方向
    eff_vector = agent.extract_vector(
        method="difference_in_means",
        positive_examples=["def fast_sort(arr): return sorted(arr)"],
        negative_examples=["def slow_sort(arr): ..."],  # O(n²) 实现
    )
    
    # 施加控制
    steered_code = agent.steer_code("def f(x): return x*2", eff_vector, strength=2.0)
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import torch

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from src.encoder import LatentCode

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
# 1. Steering Vector（转向向量数据结构）
# ═══════════════════════════════════════════════

@dataclass
class SteeringVector:
    """转向向量：从对比样本中提取的语义方向

    与 IBM activation-steering 库的 steering vector 兼容。
    """
    vector: torch.Tensor          # 转向向量 (latent_dim,)
    name: str = ""                # 方向名称（"efficiency", "correctness"）
    method: str = ""              # 提取方法（"difference_in_means", "pca_pairwise"）
    source_layer: int = -1        # 提取层（ITA 中固定为 latent space）
    strength_range: Tuple[float, float] = (0.5, 3.0)  # 推荐强度范围
    metadata: dict = field(default_factory=dict)

    @property
    def latent_dim(self) -> int:
        return self.vector.shape[0]

    def normalize(self) -> "SteeringVector":
        """L2 归一化转向向量"""
        norm = torch.norm(self.vector)
        if norm > 0:
            self.vector = self.vector / norm
        return self


# ═══════════════════════════════════════════════
# 2. Steering Agent（主类）
# ═══════════════════════════════════════════════

class SteeringAgent:
    """ITA Steering Agent — 代码语义空间的操控引擎

    复用 IBM activation-steering 库的 API 设计：
        extract_vector(method, positive, negative, ...)
        steer(latent_code, vector, strength)

    核心管线：
        1. 从正反代码样本提取语义方向 → SteeringVector
        2. 在隐空间施加转向向量 → 修改 LatentCode
        3. 全流程验证：编码→steer→解码→RTCE
    """

    def __init__(self, encoder=None):
        """
        Args:
            encoder: ITAEncoder 实例（必须实现 encode(code) → LatentCode）
                     如果为 None，则使用 mock 模式（仅测试用）
        """
        self.encoder = encoder
        self._vector_registry: Dict[str, SteeringVector] = {}

    # ── 2.1 转向向量提取方法 ──

    def extract_vector(
        self,
        method: str = "difference_in_means",
        positive_examples: Optional[List[str]] = None,
        negative_examples: Optional[List[str]] = None,
        name: str = "",
        normalize: bool = True,
        **kwargs,
    ) -> SteeringVector:
        """提取转向向量（与 IBM activation-steering API 兼容）

        Args:
            method: 提取方法
                "difference_in_means" — 正反样本均值差（最稳健）
                "pca_pairwise" — 对比对差值 PCA 取第一主成分（默认）
                "activation_addition" — 单对样本差值（最简单）
            positive_examples: 目标行为的代码样本列表
            negative_examples: 反例代码样本列表
            name: 方向名称（用于注册和缓存）
            normalize: 是否 L2 归一化

        Returns:
            SteeringVector 对象
        """
        if positive_examples is None or negative_examples is None:
            raise ValueError("positive_examples and negative_examples are required")

        method_map = {
            "difference_in_means": self._extract_difference_in_means,
            "pca_pairwise": self._extract_pca_pairwise,
            "activation_addition": self._extract_activation_addition,
        }

        if method not in method_map:
            raise ValueError(f"Unknown method: {method}. "
                             f"Choose from: {list(method_map.keys())}")

        # 所有样本先编码到隐空间
        pos_latents = self._encode_examples(positive_examples)
        neg_latents = self._encode_examples(negative_examples)

        # 提取向量
        vector = method_map[method](pos_latents, neg_latents, **kwargs)

        result = SteeringVector(
            vector=vector,
            name=name or f"{method}_vector",
            method=method,
        )

        if normalize:
            result.normalize()

        # 存入注册表
        if name:
            self._vector_registry[name] = result

        return result

    def _encode_examples(self, examples: List[str]) -> List[torch.Tensor]:
        """将代码样本批量编码为隐空间向量"""
        if self.encoder is None:
            # mock 模式：生成确定性随机向量
            return [self._mock_encode(code) for code in examples]
        return [self.encoder.encode(code).continuous for code in examples]

    def _mock_encode(self, code_text: str) -> torch.Tensor:
        """mock 编码：基于代码特征的确定性随机向量（无编码器依赖）"""
        seed = hash(code_text) & 0x7FFFFFFF
        rng = torch.Generator()
        rng.manual_seed(seed)
        vec = torch.randn(1, 256, generator=rng)
        length_factor = min(1.0, len(code_text) / 1000.0)
        vec = vec * (0.5 + length_factor * 0.5)
        return vec

    def _extract_difference_in_means(
        self,
        pos_latents: List[torch.Tensor],
        neg_latents: List[torch.Tensor],
    ) -> torch.Tensor:
        """Difference-in-Means：正反均值差

        最广泛使用的提取方法（Arditi et al. 2024, Zou et al. 2023）。
        理论最优性证明：Im & Li (2025) 证明 DiM 是最优的正反鉴别方向。
        """
        pos_mean = torch.stack(pos_latents).mean(dim=0)   # (1, latent_dim)
        neg_mean = torch.stack(neg_latents).mean(dim=0)   # (1, latent_dim)
        return (pos_mean - neg_mean).squeeze(0)            # (latent_dim,)

    def _extract_activation_addition(
        self,
        pos_latents: List[torch.Tensor],
        neg_latents: List[torch.Tensor],
    ) -> torch.Tensor:
        """Activation Addition：单对差值

        Turner et al. 2023 "Steering Language Models With Activation Engineering"
        最简单但噪声最大的方法。
        """
        # 取第一对
        return (pos_latents[0] - neg_latents[0]).squeeze(0)

    def _extract_pca_pairwise(
        self,
        pos_latents: List[torch.Tensor],
        neg_latents: List[torch.Tensor],
    ) -> torch.Tensor:
        """PCA Pairwise：对比对差值 → PCA → 第一主成分

        IBM activation-steering 库默认方法。
        将所有对比对的差值向量做 PCA，取第一主成分作为转向向量。
        比 DiM 在样本噪声大时更鲁棒。
        """
        n_pairs = min(len(pos_latents), len(neg_latents))
        if n_pairs < 2:
            logger.warning("PCA pairwise needs ≥2 pairs, falling back to DiM")
            return self._extract_difference_in_means(pos_latents, neg_latents)

        # 构建差值矩阵 (n_pairs, latent_dim)
        diffs = []
        for i in range(n_pairs):
            diff = (pos_latents[i] - neg_latents[i]).squeeze(0)
            diffs.append(diff)
        diff_matrix = torch.stack(diffs)  # (n_pairs, latent_dim)

        # 中心化
        diff_matrix = diff_matrix - diff_matrix.mean(dim=0, keepdim=True)

        # SVD 取第一主成分
        try:
            U, S, Vh = torch.linalg.svd(diff_matrix, full_matrices=False)
            principal = Vh[0, :]  # 第一右奇异向量 = 第一主成分方向
        except RuntimeError:
            # SVD 失败时回退到 DiM
            logger.warning("SVD failed, falling back to DiM")
            return self._extract_difference_in_means(pos_latents, neg_latents)

        return principal

    # ── 2.2 注册表管理 ──

    def register_vector(self, name: str, vector: SteeringVector) -> None:
        """注册一个转向向量到命名注册表"""
        vector.name = name
        self._vector_registry[name] = vector

    def get_vector(self, name: str) -> Optional[SteeringVector]:
        """从注册表获取已命名的转向向量"""
        return self._vector_registry.get(name)

    def list_vectors(self) -> List[str]:
        """列出所有已注册的转向向量名称"""
        return list(self._vector_registry.keys())

    # ── 2.3 施加控制 ──

    def steer(
        self,
        latent: "LatentCode",
        steering_vector: Union[SteeringVector, torch.Tensor],
        strength: float = 1.0,
        mode: str = "add",
    ) -> "LatentCode":
        """在隐空间施加转向向量

        Args:
            latent: ITAEncoder 输出的 LatentCode
            steering_vector: SteeringVector 对象或 torch.Tensor
            strength: 控制强度（推荐 0.5-3.0）
            mode: 干预模式
                "add" — 加法模式：latent + strength * vector
                "project" — 投影模式：将 latent 投影到向量方向
                "ablate" — 消融模式：移除向量方向的分量

        Returns:
            修改后的 LatentCode（其他字段保留）
        """
        # 取出底层 tensor
        if isinstance(steering_vector, SteeringVector):
            v = steering_vector.vector
        else:
            v = steering_vector

        # 构造新的 continuous 向量
        new_continuous = None
        if latent.continuous is not None:
            v = v.to(dtype=latent.continuous.dtype, device=latent.continuous.device)

            if mode == "add":
                new_continuous = latent.continuous + strength * v
            elif mode == "project":
                proj = torch.dot(latent.continuous.squeeze(), v) / torch.dot(v, v)
                new_continuous = proj * v
            elif mode == "ablate":
                proj = torch.dot(latent.continuous.squeeze(), v) / torch.dot(v, v)
                new_continuous = latent.continuous - proj * v
            else:
                raise ValueError(f"Unknown mode: {mode}. "
                                 f"Choose from: add, project, ablate")

        # 构造新 LatentCode（手动拷贝，避免 deepcopy tensor 错误）
        new_metadata = dict(latent.metadata)
        new_metadata["steered"] = True
        new_metadata["steering_strength"] = strength
        new_metadata["steering_mode"] = mode

        from src.encoder import LatentCode
        return LatentCode(
            code_text=latent.code_text,
            continuous=new_continuous,
            indices=latent.indices,  # 共享引用（steer 不修改 FSQ 索引）
            codes=latent.codes,
            latent_dim=latent.latent_dim,
            mode=latent.mode,
            compression_ratio=latent.compression_ratio,
            mock_mode=latent.mock_mode,
            metadata=new_metadata,
        )

    # ── 2.4 全流程操控 ──

    def steer_code(
        self,
        code_text: str,
        steering_vector: Union[SteeringVector, torch.Tensor],
        strength: float = 1.0,
        mode: str = "add",
    ) -> str:
        """完整操控管线：编码 → steer → 解码

        Args:
            code_text: 原始代码
            steering_vector: 转向向量
            strength: 控制强度
            mode: 干预模式

        Returns:
            steered_code: 操控后的代码文本
        """
        if self.encoder is None:
            logger.warning("No encoder attached — returning original code")
            return code_text

        # 编码
        latent = self.encoder.encode(code_text)

        # 施加控制
        steered_latent = self.steer(latent, steering_vector, strength, mode)

        # 解码
        recovered_code = self.encoder.decode(steered_latent)
        return recovered_code

    def round_trip_steer(
        self,
        code_text: str,
        steering_vector: Union[SteeringVector, torch.Tensor],
        strength: float = 1.0,
        mode: str = "add",
    ) -> dict:
        """全流程验证：编码 → steer → 解码 → RTCE 评估

        Args:
            code_text: 原始代码
            steering_vector: 转向向量
            strength: 控制强度
            mode: 干预模式

        Returns:
            result: {
                "original_code": str,
                "steered_code": str,
                "execution_match": bool,  # 执行等价性
                "edit_similarity": float,
                "compression_ratio": float,
                "steering_applied": bool,
                "strength": float,
            }
        """
        if self.encoder is None:
            return {
                "original_code": code_text,
                "steered_code": code_text,
                "execution_match": True,
                "edit_similarity": 1.0,
                "compression_ratio": 1.0,
                "steering_applied": False,
                "strength": strength,
                "error": "No encoder",
            }

        # 编码 → steer → 解码
        latent = self.encoder.encode(code_text)
        steered_latent = self.steer(latent, steering_vector, strength, mode)
        steered_code = self.encoder.decode(steered_latent)

        # 执行等价检查（使用 ITA 的 ExecutionEquivalence）
        try:
            from src.regression import ExecutionEquivalence
            eq = ExecutionEquivalence()
            exec_match = eq.check(code_text, steered_code)
        except ImportError:
            # fallback：文本相似度
            norm = lambda s: "".join(s.split()).lower()
            exec_match = norm(code_text) == norm(steered_code)

        # 编辑相似度
        import difflib
        edit_sim = difflib.SequenceMatcher(
            None, code_text, steered_code
        ).ratio()

        return {
            "original_code": code_text,
            "steered_code": steered_code,
            "execution_match": exec_match,
            "edit_similarity": round(edit_sim, 4),
            "compression_ratio": latent.compression_ratio if hasattr(latent, 'compression_ratio') else 0,
            "steering_applied": True,
            "strength": strength,
        }

    # ── 2.5 批量评测 ──

    def evaluate_steering(
        self,
        test_cases: List[Tuple[str, str]],
        steering_vector: SteeringVector,
        strengths: List[float] = None,
        include_ablation: bool = True,
    ) -> dict:
        """评估转向向量在不同强度下的效果（含SAE风格消融指标）

        Args:
            test_cases: [(code, expected_property), ...]
                每个测试用例包含代码和期望属性描述（仅用于日志）
            steering_vector: 待评估的转向向量
            strengths: 测试的强度列表
            include_ablation: 是否包含消融指标（因果对称性 + 因果效应量）

        Returns:
            result: {
                "vector_name": str,
                "vector_method": str,
                "by_strength": {
                    strength: {
                        "avg_edit_similarity": float,
                        "min_sim": float,
                        "max_sim": float,
                        "avg_causal_symmetry": float,     # 新增
                        "avg_causal_effect": float,        # 新增
                        "avg_forward_sim": float,          # 新增
                        "avg_reverse_sim": float,          # 新增
                    }
                },
                "total_cases": int,
                "recommended_strength": float,
                "overall_causality_score": float,          # 新增
            }
        """
        if strengths is None:
            strengths = [0.5, 1.0, 1.5, 2.0, 3.0]

        results = {}
        for s in strengths:
            sims = []
            fwd_sims = []
            rev_sims = []
            syms = []
            effs = []

            for code, _ in test_cases:
                r = self.round_trip_steer(code, steering_vector, s)
                sims.append(r["edit_similarity"])

                if include_ablation:
                    abl = self.steering_ablation(code, steering_vector, strength=s)
                    fwd_sims.append(abl["forward_edit_sim"])
                    rev_sims.append(abl["reverse_edit_sim"])
                    syms.append(abl["causal_symmetry"])
                    effs.append(abl["causal_effect"])

            entry = {
                "avg_edit_similarity": sum(sims) / len(sims),
                "min_sim": min(sims),
                "max_sim": max(sims),
            }
            if include_ablation and fwd_sims:
                entry.update({
                    "avg_causal_symmetry": sum(syms) / len(syms),
                    "avg_causal_effect": sum(effs) / len(effs),
                    "avg_forward_sim": sum(fwd_sims) / len(fwd_sims),
                    "avg_reverse_sim": sum(rev_sims) / len(rev_sims),
                })
            results[s] = entry

        # 综合因果评分：各强度 causal_effect 的平均值
        causality_scores = []
        for s, entry in results.items():
            if "avg_causal_effect" in entry:
                causality_scores.append(entry["avg_causal_effect"])

        return {
            "vector_name": steering_vector.name,
            "vector_method": steering_vector.method,
            "by_strength": results,
            "total_cases": len(test_cases),
            "recommended_strength": self._recommend_strength(results),
            "overall_causality_score": round(
                sum(causality_scores) / max(len(causality_scores), 1), 4
            ) if causality_scores else 0.0,
        }

    @staticmethod
    def _recommend_strength(
        eval_results: dict,
        method: str = "elbow",
    ) -> float:
        """从评测结果中推荐最优强度

        策略（method="elbow"）：肘部法则
            随着强度增加，编辑相似度非线性下降。
            最优强度在"收益递减的拐点"——进一步增加强度，
            编辑相似度加速下降（信息损失加速）。

        策略（method="balanced"）：选编辑相似度在 0.6-0.9 之间的最高强度
        """
        if method == "balanced":
            best = 1.0
            best_score = 0
            for s, metrics in eval_results.items():
                sim = metrics["avg_edit_similarity"]
                if 0.6 <= sim <= 0.9 and sim > best_score:
                    best = s
                    best_score = sim
            return best

        # 肘部法则：找相似度下降速率变化最大的点
        sorted_strengths = sorted(eval_results.keys())
        if len(sorted_strengths) < 3:
            return sorted_strengths[len(sorted_strengths) // 2] if sorted_strengths else 1.0

        sims = [eval_results[s]["avg_edit_similarity"] for s in sorted_strengths]

        # 计算二阶差分（下降加速率）
        diffs = [sims[i] - sims[i+1] for i in range(len(sims) - 1)]
        diffs2 = [abs(diffs[i] - diffs[i+1]) for i in range(len(diffs) - 1)]

        if not diffs2:
            return sorted_strengths[len(sorted_strengths) // 2]

        # 拐点在二阶差分最大的位置
        elbow_idx = diffs2.index(max(diffs2)) + 1  # +1 因为二阶差分的对齐
        recommended = sorted_strengths[elbow_idx]

        # 确保推荐强度在合理范围内（编辑相似度 ≥ 0.4）
        if eval_results[recommended]["avg_edit_similarity"] < 0.4:
            # 回退：找第一个编辑相似度 ≥ 0.4 的最低强度
            for s in sorted_strengths:
                if eval_results[s]["avg_edit_similarity"] >= 0.4:
                    return s
            return sorted_strengths[0]

        return recommended

    # ── 2.6 方向保真度（SAE风格评估）──

    def _directional_fidelity(
        self,
        vector: "SteeringVector",
        test_code: str,
        strength: float = 2.0,
        n_random: int = 10,
    ) -> dict:
        """方向保真度：steering 方向是否真实存在？

        仿 SAE 的 FVU 思路——对比目标方向的编辑效果 vs 随机方向的编辑效果。
        如果目标方向的效果显著偏离随机分布 → 方向是"真实"的。

        Args:
            vector: 待评估的转向向量
            test_code: 测试代码
            strength: 控制强度
            n_random: 随机方向采样数

        Returns:
            {
                "fidelity_zscore": float,       # >2 表示显著
                "target_edit_sim": float,
                "random_edit_mean": float,
                "random_edit_std": float,
                "n_random": int,
            }
        """
        # 目标方向的编辑距离
        target_result = self.round_trip_steer(test_code, vector, strength=strength)
        target_edit = target_result["edit_similarity"]

        # 随机方向的编辑距离
        if self.encoder is None:
            latent_dim = 256  # mock 默认
        else:
            sample_latent = self.encoder.encode(test_code)
            latent_dim = sample_latent.latent_dim

        random_edits = []
        for _ in range(n_random):
            rvec = torch.randn(latent_dim)
            rvec = rvec / (torch.norm(rvec) + 1e-8)
            rv = SteeringVector(vector=rvec, name="random")
            r = self.round_trip_steer(test_code, rv, strength=strength)
            random_edits.append(r["edit_similarity"])

        random_tensor = torch.tensor(random_edits, dtype=torch.float32)
        random_mean = random_tensor.mean().item()
        random_std = random_tensor.std().item() + 1e-8
        fidelity_z = (target_edit - random_mean) / random_std

        return {
            "fidelity_zscore": round(fidelity_z, 4),
            "target_edit_sim": round(target_edit, 4),
            "random_edit_mean": round(random_mean, 4),
            "random_edit_std": round(random_std, 4),
            "n_random": n_random,
        }

    # ── 2.7 消融测试（SAE风格因果验证）──

    def steering_ablation(
        self,
        code: str,
        vector: "SteeringVector",
        strength: float = 2.0,
    ) -> dict:
        """steering 消融测试

        仿 SAE 的 ablation 方法，验证 steering 方向的因果效应而非相关性：
        1. 正向 steering: code → latent + s·v → code'
        2. 反向 steering: code → latent - s·v → code''
        3. 比较: 正向和反向的编辑距离是否对称？

        Args:
            code: 测试代码
            vector: 转向向量
            strength: 控制强度

        Returns:
            {
                "forward_edit_sim": float,
                "reverse_edit_sim": float,
                "baseline_edit_sim": float,
                "causal_symmetry": float,       # 越小越对称
                "causal_effect": float,          # 越大因果效应越强
            }
        """
        forward = self.round_trip_steer(code, vector, strength=strength)
        reverse = self.round_trip_steer(code, vector, strength=-strength)
        baseline = self.round_trip_steer(code, vector, strength=0.0)

        f_sim = forward["edit_similarity"]
        r_sim = reverse["edit_similarity"]
        b_sim = baseline["edit_similarity"]

        return {
            "forward_edit_sim": round(f_sim, 4),
            "reverse_edit_sim": round(r_sim, 4),
            "baseline_edit_sim": round(b_sim, 4),
            "causal_symmetry": round(abs(f_sim - r_sim), 4),
            "causal_effect": round(abs(f_sim - b_sim) + abs(r_sim - b_sim), 4),
        }

    # ── 2.8 latent collapse 检测（仿 SAE 死亡神经元检测）──

    def check_latent_collapse(
        self,
        code_samples: List[str],
        variance_threshold: float = 0.01,
    ) -> dict:
        """检查 latent 维度的信息均匀性

        仿 SAE 的死亡神经元检测——检查 ITA latent 中是否有
        某些维度在代码样本上几乎不变化（"塌缩"）。

        Args:
            code_samples: 代码样本列表
            variance_threshold: 方差阈值，低于此值视为塌缩

        Returns:
            {
                "collapsed_dims": int,
                "total_dims": int,
                "collapse_rate": float,
                "variance_per_dim": List[float],
                "entropy_distribution": List[float],
                "healthy": bool,        # collapse_rate < 5%
            }
        """
        if self.encoder is None:
            return {
                "healthy": True,
                "error": "No encoder attached",
                "collapsed_dims": 0,
                "total_dims": 0,
                "collapse_rate": 0.0,
                "variance_per_dim": [],
                "entropy_distribution": [],
            }

        latents = []
        for code in code_samples:
            latent = self.encoder.encode(code).continuous.squeeze()
            latents.append(latent)

        latent_stack = torch.stack(latents)  # (n_samples, latent_dim)

        variance_per_dim = latent_stack.var(dim=0)  # (latent_dim,)
        collapsed_dims = (variance_per_dim < variance_threshold).sum().item()
        total_dims = latent_stack.shape[1]

        # 信息熵分布：每个维度的方差占总方差的比例
        total_variance = variance_per_dim.sum()
        if total_variance > 0:
            entropy_dist = (variance_per_dim / total_variance).tolist()
        else:
            entropy_dist = [1.0 / total_dims] * total_dims

        return {
            "collapsed_dims": collapsed_dims,
            "total_dims": total_dims,
            "collapse_rate": round(collapsed_dims / max(total_dims, 1), 4),
            "variance_per_dim": [round(v.item(), 6) for v in variance_per_dim],
            "entropy_distribution": [round(e.item() if hasattr(e, "item") else e, 6)
                                      for e in entropy_dist],
            "healthy": collapsed_dims / max(total_dims, 1) < 0.05,
        }

    # ── 2.9 latent collapse 可视化报告 ──

    def report_latent_collapse(
        self,
        code_samples: List[str],
        top_n: int = 10,
        variance_threshold: float = 0.01,
    ) -> str:
        """生成 latent collapse 文本可视化报告

        在 check_latent_collapse() 的结构化数据基础上，
        生成人类可读的 Markdown 报告，包含：
        - 总体健康状况
        - 方差分布 ASCII 柱状图
        - 塌缩维度 Top-N 列表
        - 信息集中度（多少维度占 90% 方差）

        Returns:
            str: Markdown 格式的报告文本
        """
        data = self.check_latent_collapse(code_samples, variance_threshold)
        if "error" in data:
            return f"⚠️ Latent Collapse Report: {data['error']}"

        total = data["total_dims"]
        collapsed = data["collapsed_dims"]
        collapsed_rate = data["collapse_rate"]
        healthy = data["healthy"]
        var_per_dim = data["variance_per_dim"]
        entropy = data["entropy_distribution"]

        # 排序方差
        sorted_vars = sorted(var_per_dim, reverse=True)

        # 计算集中度：多少维度贡献了 90% 的方差
        cumsum = 0.0
        dims_for_90 = 0
        for v in sorted_vars:
            cumsum += v
            dims_for_90 += 1
            if cumsum >= 0.9 * sum(var_per_dim):
                break

        lines = []
        lines.append("## Latent 维度健康报告")
        lines.append("")
        lines.append(f"- **总维度数**: {total}")
        lines.append(f"- **塌缩维度数** (var < {variance_threshold}): {collapsed}")
        lines.append(f"- **塌缩率**: {collapsed_rate:.1%}")
        lines.append(f"- **状态**: {'🟢 健康' if healthy else '🔴 异常'}")
        lines.append(f"- **90% 方差占用维度数**: {dims_for_90}/{total} "
                     f"({dims_for_90/max(total,1)*100:.0f}%)")
        lines.append("")

        # ASCII 柱状图：方差分布（分 10 桶）
        if sorted_vars:
            max_var = max(sorted_vars) or 1
            num_buckets = 10
            bucket_size = (max_var - min(sorted_vars)) / num_buckets if max_var > 0 else 1
            buckets = [0] * num_buckets
            bucket_labels = []
            for i in range(num_buckets):
                lo = min(sorted_vars) + i * bucket_size
                hi = lo + bucket_size
                bucket_labels.append(f"{lo:.4f}-{hi:.4f}")
            for v in sorted_vars:
                idx = min(int((v - min(sorted_vars)) / (bucket_size + 1e-12)), num_buckets - 1)
                buckets[idx] += 1

            lines.append("### 方差分布（按 10 分桶）")
            lines.append("")
            max_count = max(buckets) or 1
            for i in range(num_buckets):
                bar_len = int(buckets[i] / max_count * 30)
                bar = "█" * bar_len
                pct = buckets[i] / max(total, 1) * 100
                lines.append(f"  [{bucket_labels[i]:>20s}] {bar} {buckets[i]:>3d} ({pct:.1f}%)")
            lines.append("")

        # 塌缩维度 Top-N
        if collapsed > 0:
            # 找出方差最小的 N 个维度
            indexed = list(enumerate(var_per_dim))
            indexed.sort(key=lambda x: x[1])
            lines.append(f"### Top-{min(top_n, collapsed)} 最塌缩维度")
            lines.append("")
            for idx, var in indexed[:min(top_n, collapsed)]:
                lines.append(f"  - dim #{idx}: var = {var:.6f}")
            lines.append("")

        # 信息熵分布
        if entropy:
            # 前 N 个熵最高的维度
            indexed_ent = list(enumerate(entropy))
            indexed_ent.sort(key=lambda x: -x[1])
            lines.append(f"### Top-{min(top_n, total)} 信息量最高维度（贡献最大方差比例）")
            lines.append("")
            for idx, e in indexed_ent[:min(top_n, total)]:
                pct = e * 100
                bar_len = int(e * 50)
                bar = "░" * bar_len
                lines.append(f"  dim #{idx:>4d}: {bar} {pct:.2f}%")
            lines.append("")

        lines.append("---")
        lines.append("*Latent Collapse Report · 仿 SAE 死亡神经元检测*")

        return "\n".join(lines)

    # ── 2.10 方向正交性分析（steering disentanglement）──

    def check_steering_disentanglement(
        self,
        code: str,
        vector_names: List[str],
    ) -> dict:
        """检查多个 steering 方向之间的正交性/纠缠程度

        验证：施加方向 A 的 steering 是否影响 latent 在方向 B 上的投影。
        如果方向是正交/干净的，施加 A 不应该影响 B 的投影。
        如果方向是纠缠的，A 的 steering 会显著改变 B 的投影。

        Args:
            code: 测试代码
            vector_names: 要检查的方向名称列表（已通过 extract_vector 注册）

        Returns:
            {
                "interactions": {
                    "vec_A→vec_B": {
                        "projection_before": float,
                        "projection_after": float,
                        "change": float,         # >0.1 表示纠缠
                        "entangled": bool,
                    }
                },
                "orthogonality_matrix": {
                    "vec_A": { "vec_B": cos_sim, ... },
                    ...
                },
                "most_entangled_pairs": [(pair, change), ...],
                "healthy": bool,  # 所有交互 < 0.1
            }
        """
        vectors = {}
        for name in vector_names:
            v = self.get_vector(name)
            if v is None:
                raise ValueError(f"Vector '{name}' not registered. "
                                 f"Call extract_vector() first.")
            vectors[name] = v

        # 编码测试代码
        if self.encoder is None:
            latent_dim = 256
            rng = torch.Generator()
            rng.manual_seed(hash(code) & 0x7FFFFFFF)
            latent_tensor = torch.randn(1, latent_dim, generator=rng)
            # DummyLatent：用于 steer() 调用（无编码器模式）
            from collections import namedtuple
            LatentFields = ["continuous", "code_text", "indices", "codes",
                            "latent_dim", "mode", "compression_ratio",
                            "mock_mode", "metadata"]
            DummyLatent = namedtuple("DummyLatent", LatentFields)
            latent = DummyLatent(
                continuous=latent_tensor,
                code_text=code, indices=None, codes=None,
                latent_dim=latent_dim, mode="continuous",
                compression_ratio=1.0, mock_mode=True,
                metadata={},
            )
        else:
            latent = self.encoder.encode(code)
            latent_tensor = latent.continuous

        interactions = {}
        for name_i, vec_i in vectors.items():
            for name_j, vec_j in vectors.items():
                if name_i == name_j:
                    continue

                # 施加前在 vec_j 上的投影
                proj_before = torch.dot(
                    latent_tensor.squeeze(), vec_j.vector
                ).item()

                # 施加 vec_i
                steered = self.steer(
                    latent if self.encoder else type("DummyLatent", (), {
                        "continuous": latent_tensor,
                        "code_text": code, "indices": None, "codes": None,
                        "latent_dim": latent_dim, "mode": "continuous",
                        "compression_ratio": 1.0, "mock_mode": True,
                        "metadata": {},
                    })(),
                    vec_i,
                    strength=2.0,
                )
                steered_t = steered.continuous

                # 施加后在 vec_j 上的投影
                proj_after = torch.dot(
                    steered_t.squeeze(), vec_j.vector
                ).item()

                change = abs(proj_after - proj_before)
                interactions[f"{name_i}→{name_j}"] = {
                    "projection_before": round(proj_before, 6),
                    "projection_after": round(proj_after, 6),
                    "change": round(change, 6),
                    "entangled": change > 0.1,
                }

        # 正交矩阵：方向间的余弦相似度
        ortho_matrix = {}
        for name_i, vec_i in vectors.items():
            ortho_matrix[name_i] = {}
            for name_j, vec_j in vectors.items():
                if name_i == name_j:
                    ortho_matrix[name_i][name_j] = 0.0
                else:
                    cos_sim = torch.dot(
                        vec_i.vector, vec_j.vector
                    ).item()
                    ortho_matrix[name_i][name_j] = round(cos_sim, 6)

        # 最纠缠的交互对
        entangled_pairs = [
            (pair, d["change"])
            for pair, d in interactions.items()
        ]
        entangled_pairs.sort(key=lambda x: -x[1])

        all_changes = [d["change"] for d in interactions.values()]
        healthy = all(c < 0.1 for c in all_changes) if all_changes else True

        return {
            "interactions": interactions,
            "orthogonality_matrix": ortho_matrix,
            "most_entangled_pairs": entangled_pairs[:5],
            "healthy": healthy,
            "n_vectors_checked": len(vector_names),
        }


    # ── 2.11 序列控制（sequential steering）──

    def steer_sequence(
        self,
        code: str,
        steering_plan: List[Tuple[Union[SteeringVector, str], float]],
        track_interference: bool = True,
    ) -> dict:
        """多向量序列控制 + 每步干扰追踪

        将多个转向向量按顺序叠加到同一个 latent 编码上，
        并追踪每一步对后续方向的干扰影响。

        Args:
            code: 输入代码
            steering_plan: [(vector_or_name, strength), ...] 控制计划
                每项是 (向量/名称, 强度) 元组
            track_interference: 是否追踪步间干扰

        Returns:
            {
                "original_code": str,
                "final_code": str,
                "steps": [
                    {
                        "step": int,
                        "vector_name": str,
                        "strength": float,
                        "code_before": str,
                        "code_after": str,
                        "edit_similarity": float,
                        "interference": {     # 仅 track_interference=True
                            "on_remaining": {
                                next_vec_name: proj_before_projection,
                                ...
                            }
                        }
                    },
                    ...
                ],
                "overall_edit_similarity": float,
                "interference_warnings": List[str],
            }

        Raises:
            ValueError: 如果 steering_plan 中的名称未注册（非 SteeringVector 对象时）
        """
        if not steering_plan:
            return {"error": "Empty steering plan"}

        # 解析 steering_plan：将名称转为向量对象
        resolved_plan = []
        for item in steering_plan:
            if isinstance(item[0], SteeringVector):
                resolved_plan.append(item)
            elif isinstance(item[0], str):
                vec = self.get_vector(item[0])
                if vec is None:
                    raise ValueError(
                        f"Vector '{item[0]}' not registered. "
                        f"Call extract_vector() first. "
                        f"Registered: {self.list_vectors()}"
                    )
                resolved_plan.append((vec, item[1]))
            else:
                raise TypeError(f"Expected SteeringVector or str, got {type(item[0])}")

        # 编码
        if self.encoder is None:
            seed = hash(code) & 0x7FFFFFFF
            rng = torch.Generator()
            rng.manual_seed(seed)
            current_tensor = torch.randn(1, 256, generator=rng)
            current_code = code
        else:
            current_code = code

        steps = []
        total_sims = []

        for step_idx, (vec, strength) in enumerate(resolved_plan):
            # 编码（如果没编码器，用之前的 tensor）
            if self.encoder:
                latent = self.encoder.encode(current_code)
                current_tensor = latent.continuous.clone()

            code_before = current_code

            # 构建跟踪信息
            interference_info = {}
            if track_interference and step_idx < len(resolved_plan) - 1:
                remaining_vecs = resolved_plan[step_idx + 1:]
                for rv, _ in remaining_vecs:
                    rv_vec = rv.vector.to(current_tensor.device)
                    proj = torch.dot(
                        current_tensor.squeeze(), rv_vec
                    ).item()
                    interference_info["on_remaining"] = interference_info.get("on_remaining", {})
                    interference_info["on_remaining"][rv.name or "unnamed"] = round(proj, 6)

            # 施加 steering
            if self.encoder:
                from collections import namedtuple
                LatentFields = ["continuous", "code_text", "indices", "codes",
                                "latent_dim", "mode", "compression_ratio",
                                "mock_mode", "metadata"]
                DummyLatent = namedtuple("DummyLatent", LatentFields)
                latent = DummyLatent(
                    continuous=current_tensor,
                    code_text=current_code, indices=None, codes=None,
                    latent_dim=current_tensor.shape[-1], mode="continuous",
                    compression_ratio=1.0, mock_mode=self.encoder is None,
                    metadata={},
                )
                steered = self.steer(latent, vec, strength)
                # 解码回代码
                if hasattr(self.encoder, 'decode'):
                    try:
                        code_after = self.encoder.decode(steered.continuous)
                    except (NotImplementedError, AttributeError, TypeError):
                        code_after = f"{current_code} [steered: {vec.name or 'unnamed'} @ {strength}]"
                else:
                    code_after = f"{current_code} [steered: {vec.name or 'unnamed'} @ {strength}]"
                current_code = code_after
                current_tensor = steered.continuous
            else:
                # mock 模式：简单标记
                from collections import namedtuple
                LatentFields = ["continuous", "code_text", "indices", "codes",
                                "latent_dim", "mode", "compression_ratio",
                                "mock_mode", "metadata"]
                DummyLatent = namedtuple("DummyLatent", LatentFields)
                current_tensor = current_tensor.unsqueeze(0) if current_tensor.dim() == 1 else current_tensor
                steered_latent = self.steer(
                    DummyLatent(
                        continuous=current_tensor,
                        code_text=current_code, indices=None, codes=None,
                        latent_dim=current_tensor.shape[-1], mode="continuous",
                        compression_ratio=1.0, mock_mode=True,
                        metadata={},
                    ),
                    vec, strength,
                )
                current_tensor = steered_latent.continuous
                code_after = f"{current_code} [steered: {vec.name or 'unnamed'} @ {strength}]"
                current_code = code_after

            # 编辑相似度（mock 模式为 1.0）
            sim = 1.0
            total_sims.append(sim)

            step_entry = {
                "step": step_idx + 1,
                "vector_name": vec.name or "unnamed",
                "vector_method": vec.method,
                "strength": strength,
                "code_before": code_before,
                "code_after": code_after,
                "edit_similarity": sim,
            }
            if interference_info:
                step_entry["interference"] = interference_info

            steps.append(step_entry)

        overall_sim = sum(total_sims) / max(len(total_sims), 1)

        # 生成干扰警告
        interference_warnings = []
        for step in steps:
            if "interference" in step and "on_remaining" in step["interference"]:
                for vec_name, proj in step["interference"]["on_remaining"].items():
                    if abs(proj) > 0.5:
                        interference_warnings.append(
                            f"Step {step['step']} ({step['vector_name']}): "
                            f"significant projection on '{vec_name}' ({proj:.3f})"
                        )

        return {
            "original_code": code,
            "final_code": current_code,
            "steps": steps,
            "overall_edit_similarity": round(overall_sim, 4) if total_sims else 0.0,
            "interference_warnings": interference_warnings,
        }


# ═══════════════════════════════════════════════
# 3. 预置转向向量（工厂方法）
# ═══════════════════════════════════════════════

# 当编码器为 mock 模式时，预置向量提供可复现的测试用例
_PRESET_SEEDS = {
    "efficiency": 42,
    "correctness": 123,
    "verbosity": 456,
    "style_simple": 789,
}


def preset_vector(name: str, latent_dim: int = 256) -> SteeringVector:
    """生成预置转向向量（仅用于测试和演示）

    这些向量在 mock 模式下有确定性的行为，方便功能验证。
    实际使用时必须用 extract_vector() 从真实代码样本提取。
    """
    seed = _PRESET_SEEDS.get(name, hash(name) & 0x7FFFFFFF)
    rng = torch.Generator()
    rng.manual_seed(seed)
    vec = torch.randn(latent_dim, generator=rng)
    vec = vec / torch.norm(vec)  # L2 归一化

    return SteeringVector(
        vector=vec,
        name=name,
        method="preset",
        metadata={"preset": True, "seed": seed},
    )
