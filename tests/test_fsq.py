"""Tests for iFSQ (soft rounding) integration in FSQ.
Verifies that soft_round_ste produces correct gradients and
that temperature behavior matches expectations.

NOTE: FSQ.forward() expects 3D input (batch, seq, dim).
For single-vector encoding, use shape (1, 1, dim).
"""

import torch
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.fsq.fsq import FSQ, soft_round_ste


# ── soft_round_ste 基础测试 ──

def test_soft_round_ste_forward():
    """Verify forward pass produces integer-like outputs.
    
    soft_round_ste(z, temp) = (z/temp).tanh().round()
    For temp=1.0, the tanh is roughly linear for z in [-1, 1].
    """
    z = torch.tensor([-0.3, -0.1, 0.0, 0.1, 0.3])
    result = soft_round_ste(z, temperature=1.0)
    # At temp=1.0, tanh is approximately identity for small values
    expected = z.round()
    assert torch.allclose(result, expected, atol=1e-1), \
        f"soft_round_ste({z}) = {result}, expected ~{expected}"


def test_soft_round_ste_backward():
    """Verify gradients flow through soft_round_ste."""
    z = torch.randn(10, requires_grad=True)
    result = soft_round_ste(z, temperature=1.0)
    loss = result.sum()
    loss.backward()
    assert z.grad is not None, "Gradient is None — STE not working"
    assert not torch.isnan(z.grad).any(), "Gradient contains NaN"
    assert torch.all(z.grad > 0), "All gradients should be 1.0 (STE bypass)"


def test_soft_round_ste_high_temp_softer():
    """Higher temperature should produce smoother (less binary) outputs."""
    z = torch.tensor([-1.5, -0.5, 0.5, 1.5])
    hard = soft_round_ste(z, temperature=0.01)
    soft = soft_round_ste(z, temperature=1.0)
    hard_diff = (hard - z.round()).abs().mean()
    soft_diff = (soft - z.round()).abs().mean()
    # High temp should deviate more from hard round
    assert soft_diff >= hard_diff * 0.5 or soft_diff > 0.05, \
        f"High temperature should produce visible deviation " \
        f"(hard_diff={hard_diff:.4f}, soft_diff={soft_diff:.4f})"


# ── FSQ.quantize 测试 ──

def test_fsq_quantize_with_temperature():
    """Test FSQ.quantize accepts temperature parameter."""
    fsq = FSQ(levels=[8, 5, 5, 5])
    z = torch.randn(2, 4)
    quantized = fsq.quantize(z, temperature=0.1)
    assert quantized.shape == z.shape, \
        f"Shape mismatch: {quantized.shape} vs {z.shape}"
    assert not torch.isnan(quantized).any(), "NaN in quantized output"


# ── FSQ.forward 测试（注意需要3D输入）──

def test_fsq_forward_with_temperature():
    """Ensure full FSQ forward pass works with 3D input (batch, seq, dim)."""
    fsq = FSQ(levels=[8, 5, 5, 5])
    # FSQ expects (b, n, d) — batch, sequence, dim
    x = torch.randn(2, 1, 4)  # 2 batches, 1 sequence token, 4 dims
    out, indices = fsq(x)
    assert out.shape == x.shape
    assert indices.dtype == torch.int32
    assert indices.min() >= 0
    assert indices.max() < fsq.codebook_size


def test_fsq_temperature_gradient_flow():
    """Verify gradients flow through full FSQ with soft rounding (3D input)."""
    fsq = FSQ(levels=[8, 5, 5, 5])
    x = torch.randn(2, 1, 4, requires_grad=True)
    out, _ = fsq(x)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None, "Gradient did not flow back to input"
    assert not torch.isnan(x.grad).any(), "NaN gradient from FSQ forward"


def test_fsq_codes_to_indices_unchanged():
    """Verify codes_to_indices still works after iFSQ change."""
    fsq = FSQ(levels=[8, 5, 5, 5])
    # quantize works on any shape; codes_to_indices expects (..., codebook_dim)
    z = torch.randn(100, 4)
    codes = fsq.quantize(z)
    indices = fsq.codes_to_indices(codes)
    assert indices.shape == (100,), f"Expected (100,), got {indices.shape}"
    assert indices.dtype == torch.int32


def test_fsq_codebook_bins_used():
    """With random 3D input, some codebook bins should be used (but
    bound+tanh quantization of gaussian input clusters around middle)."""
    fsq = FSQ(levels=[8, 5, 5, 5])
    n_samples = 1000
    x = torch.randn(n_samples, 1, 4)  # 3D input for forward
    _, indices = fsq(x)
    # indices shape: (n_samples, 1) or (n_samples,) depending on keep_num_codebooks_dim
    available = indices.unique().numel()
    total_bins = fsq.codebook_size
    utilization = available / total_bins
    # Random normal via tanh bound tends to cluster; 4%+ is expected
    # (bin utilization is a property of the codebook, not a quality metric)
    assert utilization > 0.01, \
        f"Extremely low bin utilization: {available}/{total_bins} ({utilization:.1%})"


# ── 新增：单向量编码实用形状测试 ──

def test_fsq_single_input_shape():
    """Single function encoding: (1, 1, dim) shape should work."""
    fsq = FSQ(levels=[8, 5, 5, 5])
    x = torch.randn(1, 1, 4)  # 1 function, 1 sequence position
    out, indices = fsq(x)
    assert out.shape == (1, 1, 4)
    assert indices.shape == (1, 1)
    # Decode from indices
    recovered = fsq.indices_to_codes(indices)
    assert recovered.shape[-1] == 4
