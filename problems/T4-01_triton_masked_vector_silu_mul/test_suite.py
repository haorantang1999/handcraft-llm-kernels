"""T4-01 · 自动化测试套件：带边界掩码的融合 SwiGLU 激活乘法。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. 元素总数是质数（100003），不能被 BLOCK_SIZE=1024 整除
  2. BF16 大数值输入在寄存器内转 float32 计算
  3. 非连续张量输入
  4. n % BLOCK_SIZE == 0 的常规对齐形状
  5. 全 0 输入 -> 输出全 0
  6. 输出 shape / dtype / finite 契约

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3）。本机无 CUDA 时 Track 4 的执行
整体优雅跳过（SKIPPED_CUDA），因此额外的 pytest 用例用**纯 PyTorch 在 CPU 上复刻
kernel 的「cdiv 网格 + lane 掩码」语义**，离线也能验证公式与边界索引逻辑。
"""

import sys

import pytest
import torch

from engine.harness import CaseSpec, load_sibling, randn, rng, run_case

PROBLEM_ID = "T4-01"

_BLOCK = 1024

_CASE_CFG = {
    "normal_aligned": dict(shape=(2, 16, 64), dtype=torch.float32, scale=1.0, layout="dense"),
    "prime_size": dict(shape=(1, 100003), dtype=torch.float32, scale=1.0, layout="dense"),
    "degenerate_bf16_extreme": dict(shape=(64, 32), dtype=torch.bfloat16, scale=1e3, layout="dense"),
    "degenerate_zero": dict(shape=(3, 7, 64), dtype=torch.float32, scale=0.0, layout="dense"),
    "noncontiguous_view": dict(shape=(2, 16, 64), dtype=torch.float32, scale=1.0, layout="transposed"),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_aligned",
        kind="normal",
        seed=410101,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=False,
        note="FP32 常规对齐形状 2x16x64 = 2048 = 2 x BLOCK_SIZE，cdiv 与整除等价",
    ),
    CaseSpec(
        name="prime_size",
        kind="prime",
        seed=410202,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=False,
        note="元素总数 100003（质数）无法被 BLOCK_SIZE 整除：击穿漏 mask / grid 整除",
    ),
    CaseSpec(
        name="degenerate_bf16_extreme",
        kind="degenerate",
        seed=410303,
        rtol=2e-2,
        atol=5e-3,
        requires_grad=False,
        note="BF16 + 1e3 量级激活：必须在寄存器内转 float32 计算 sigmoid",
    ),
    CaseSpec(
        name="degenerate_zero",
        kind="degenerate",
        seed=410304,
        rtol=1e-6,
        atol=1e-7,
        requires_grad=False,
        note="全 0 输入：silu(0)=0.5，输出必须恒为 0 且无 NaN",
    ),
    CaseSpec(
        name="noncontiguous_view",
        kind="noncontiguous",
        seed=410404,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=False,
        note="transpose 得到的非连续 [B, S, D] 输入（禁止依赖 .view()）",
    ),
]


def _device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def make_inputs(case: CaseSpec) -> dict:
    """确定性的用例构造器（候选侧与参考侧各调用一次，必须逐位一致）。"""
    cfg = _CASE_CFG[case.name]
    dtype = cfg["dtype"]
    scale = cfg["scale"]
    device = _device()
    if cfg["layout"] == "transposed":
        # 先在设备上构造连续的 [B, D, S]，再 transpose 成非连续 [B, S, D]
        batch, seq, dim = cfg["shape"]
        base_gate = randn((batch, dim, seq), case.seed, scale=scale).to(device).to(dtype)
        base_up = randn((batch, dim, seq), case.seed + 1, scale=scale).to(device).to(dtype)
        gate = base_gate.transpose(1, 2)
        up = base_up.transpose(1, 2)
        assert not gate.is_contiguous(), "noncontiguous 用例必须构造出非连续张量"
    elif scale == 0.0:
        gate = torch.zeros(cfg["shape"], dtype=dtype, device=device)
        up = torch.zeros(cfg["shape"], dtype=dtype, device=device)
    else:
        gate = randn(cfg["shape"], case.seed, scale=scale).to(device).to(dtype)
        up = randn(cfg["shape"], case.seed + 1, scale=scale).to(device).to(dtype)
    return {"gate": gate, "up": up}


def make_entry(impl, inputs: dict):
    return impl.triton_swiglu_mul


def forward(entry, inputs: dict):
    return entry(inputs["gate"], inputs["up"])


def post_check(candidate, reference, case: CaseSpec, ctx: dict):
    """输出结构 / dtype / 数值有限性契约（NaN 在默认比较器里不会被判错，必须显式拦）。"""
    out = ctx["out"]
    gate = ctx["inputs"]["gate"]
    if not isinstance(out, torch.Tensor):
        return {"ok": False, "stage": "shape", "detail": f"forward 必须返回 Tensor，实际 {type(out).__name__}"}
    if tuple(out.shape) != tuple(gate.shape):
        return {
            "ok": False,
            "stage": "shape",
            "detail": f"输出 shape {tuple(out.shape)} 与输入 shape {tuple(gate.shape)} 不一致",
        }
    if out.dtype != gate.dtype:
        return {
            "ok": False,
            "stage": "shape",
            "detail": f"输出 dtype={out.dtype} 与输入 dtype={gate.dtype} 不一致",
        }
    if not bool(torch.isfinite(out.detach().to(torch.float32)).all()):
        return {"ok": False, "stage": "numerical", "detail": "输出包含 NaN/Inf（掩码或数值稳定性不达标）"}
    return None


# ---------------------------------------------------------------------------
# pytest: 纯 PyTorch oracle（CPU 可跑的独立性质测试，不 import reference）
# ---------------------------------------------------------------------------
def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _masked_block_oracle(gate: torch.Tensor, up: torch.Tensor, block: int = _BLOCK) -> torch.Tensor:
    """用纯 PyTorch 复刻 Triton kernel 的 cdiv 网格 + lane 掩码语义。"""
    gate_flat = gate.detach().reshape(-1).to(torch.float32)
    up_flat = up.detach().reshape(-1).to(torch.float32)
    n_elements = gate_flat.numel()
    out = torch.zeros(n_elements, dtype=torch.float32)
    grid = _ceil_div(n_elements, block)  # triton.cdiv 语义
    for pid in range(grid):
        offsets = torch.arange(pid * block, (pid + 1) * block)
        mask = offsets < n_elements
        valid = offsets[mask]
        g = gate_flat[valid]
        u = up_flat[valid]
        out[valid] = g * torch.sigmoid(g) * u
    return out


def _reference():
    return load_sibling(__file__, "reference")


def _suite():
    return sys.modules[__name__]


def test_problem_id_and_case_kinds():
    assert PROBLEM_ID == "T4-01"
    kinds = {case.kind for case in CASE_SPECS}
    assert kinds == {"normal", "prime", "degenerate", "noncontiguous"}
    assert not any(case.requires_grad for case in CASE_SPECS), "本题 requires_grad=False"


def test_public_api_surface():
    reference = _reference()
    assert callable(reference.triton_swiglu_mul)


def test_reference_degrades_gracefully_without_cuda():
    if torch.cuda.is_available():
        pytest.skip("本机有 CUDA，无卡降级路径不适用")
    reference = _reference()
    with pytest.raises(RuntimeError, match="requires CUDA"):
        reference.triton_swiglu_mul(torch.zeros(8), torch.zeros(8))


def test_masked_block_semantics_on_prime_length():
    """质数长度下，cdiv 网格 + lane 掩码的结果必须与逐元素公式完全一致。"""
    n = 1031  # 质数，不能被 1024 整除
    gate = torch.randn(n, generator=rng(1101))
    up = torch.randn(n, generator=rng(1102))
    out = _masked_block_oracle(gate, up)
    expected = gate * torch.sigmoid(gate) * up
    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-7)


def test_tail_elements_are_covered_by_cdiv_grid():
    """N=100003 时尾部 675 个元素也必须被计算（grid 漏一块会留下 0）。"""
    n = 100003
    gate = torch.ones(n)
    up = torch.ones(n)
    out = _masked_block_oracle(gate, up)
    assert out.numel() == n
    silu_one = float(torch.sigmoid(torch.tensor(1.0)))
    torch.testing.assert_close(out, torch.full((n,), silu_one), rtol=1e-6, atol=1e-7)


def test_noncontiguous_input_matches_direct_formula():
    base_gate = torch.randn((2, 64, 16), generator=rng(33))
    base_up = torch.randn((2, 64, 16), generator=rng(34))
    gate = base_gate.transpose(1, 2)
    up = base_up.transpose(1, 2)
    assert not gate.is_contiguous()
    got = _masked_block_oracle(gate, up)
    expected = (gate * torch.sigmoid(gate) * up).reshape(-1)
    torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-7)


def test_bf16_large_activation_stays_finite_in_float32():
    """BF16 下 1e3 的激活：中间量在 fp32 中计算，结果必须有限且等于 1e6 量级。"""
    gate = torch.full((64, 32), 1000.0, dtype=torch.bfloat16)
    up = torch.full((64, 32), 1000.0, dtype=torch.bfloat16)
    out = _masked_block_oracle(gate, up).reshape(gate.shape)
    assert torch.isfinite(out).all()
    expected = (gate.to(torch.float32) * torch.sigmoid(gate.to(torch.float32)) * up.to(torch.float32))
    torch.testing.assert_close(out, expected, rtol=2e-3, atol=2.0)


def test_zero_input_returns_zero():
    gate = torch.zeros(1344)
    up = torch.zeros(1344)
    out = _masked_block_oracle(gate, up)
    torch.testing.assert_close(out, torch.zeros_like(out))


# ---------------------------------------------------------------------------
# pytest: GPU 环境下的全量自洽检查（无卡自动 skip，算 pass）
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_reference_case_matrix_is_self_consistent():
    reference = _reference()
    for case in CASE_SPECS:
        outcome = run_case(reference, reference, _suite(), case)
        assert outcome["ok"], f"reference 在 case={case.name} 失败: {outcome['detail']}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_buggy_variants_are_caught_by_suite():
    reference = _reference()
    for variant in (1, 2):
        buggy = load_sibling(__file__, f"buggy_{variant}")
        outcomes = [run_case(buggy, reference, _suite(), case) for case in CASE_SPECS]
        assert any(not item["ok"] for item in outcomes), f"buggy_{variant} 未被任何用例抓住"


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
