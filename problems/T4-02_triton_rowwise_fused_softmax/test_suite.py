"""T4-02 · 自动化测试套件：单次驻留 SRAM 的 Row-wise Fused Softmax。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. 列数 N 不是 2 的整数次幂（N=1300，BLOCK_SIZE=2048）
  2. 越界填充列必须是 -inf 而非 0.0
  3. 极大幅值 logits 必须先减行最大值
  4. 全 0 行 -> 均匀分布 1/N
  5. 非连续输入
  6. 输出 dtype 与行和为 1 的契约

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3）。本机无 CUDA 时 Track 4 整体
优雅跳过（SKIPPED_CUDA），额外的 pytest 用例用纯 PyTorch 在 CPU 上复刻
kernel 的「next_power_of_2 填充 + other=-inf + 减最大值」语义，离线验证公式与边界。
"""

import sys

import pytest
import torch

from engine.harness import CaseSpec, load_sibling, randn, rng, run_case

PROBLEM_ID = "T4-02"

_CASE_CFG = {
    "normal_pow2_cols": dict(shape=(128, 256), dtype=torch.float32, scale=1.0, layout="dense"),
    "prime_cols": dict(shape=(37, 1300), dtype=torch.float32, scale=1.0, layout="dense"),
    "degenerate_large_logits": dict(shape=(8, 512), dtype=torch.float32, scale=1e4, layout="dense"),
    "degenerate_zero": dict(shape=(4, 128), dtype=torch.float32, scale=0.0, layout="dense"),
    "noncontiguous_view": dict(shape=(64, 256), dtype=torch.float32, scale=1.0, layout="transposed"),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_pow2_cols",
        kind="normal",
        seed=420101,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=False,
        note="N=256 是 2 的幂：mask 全真、无填充列，other 取值不影响结果",
    ),
    CaseSpec(
        name="prime_cols",
        kind="prime",
        seed=420202,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=False,
        note="N=1300 非 2 次幂，BLOCK_SIZE=2048：击穿 other=0.0 填充错误",
    ),
    CaseSpec(
        name="degenerate_large_logits",
        kind="degenerate",
        seed=420303,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=False,
        note="|x|~1e4 档位：不先减行最大值会让 exp 溢出成 Inf/NaN",
    ),
    CaseSpec(
        name="degenerate_zero",
        kind="degenerate",
        seed=420304,
        rtol=1e-6,
        atol=1e-7,
        requires_grad=False,
        note="全 0 行：必须退化为均匀分布 1/N，行和严格为 1",
    ),
    CaseSpec(
        name="noncontiguous_view",
        kind="noncontiguous",
        seed=420404,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=False,
        note="transpose 得到的非连续 [M, N] 输入（禁止依赖 .view()）",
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
        # 先在设备上构造连续的 [N, M]，再 transpose 成非连续 [M, N]
        n_rows, n_cols = cfg["shape"]
        base = randn((n_cols, n_rows), case.seed, scale=scale).to(device).to(dtype)
        x = base.transpose(0, 1)
        assert not x.is_contiguous(), "noncontiguous 用例必须构造出非连续张量"
    elif scale == 0.0:
        x = torch.zeros(cfg["shape"], dtype=dtype, device=device)
    else:
        x = randn(cfg["shape"], case.seed, scale=scale).to(device).to(dtype)
    return {"x": x}


def make_entry(impl, inputs: dict):
    return impl.triton_fused_softmax


def forward(entry, inputs: dict):
    return entry(inputs["x"])


def post_check(candidate, reference, case: CaseSpec, ctx: dict):
    """输出结构 / dtype / 有限性 / 行和契约（NaN 在默认比较器里不会被判错，必须显式拦）。"""
    out = ctx["out"]
    x = ctx["inputs"]["x"]
    if not isinstance(out, torch.Tensor):
        return {"ok": False, "stage": "shape", "detail": f"forward 必须返回 Tensor，实际 {type(out).__name__}"}
    if tuple(out.shape) != tuple(x.shape):
        return {
            "ok": False,
            "stage": "shape",
            "detail": f"输出 shape {tuple(out.shape)} 与输入 shape {tuple(x.shape)} 不一致",
        }
    if out.dtype != x.dtype:
        return {"ok": False, "stage": "shape", "detail": f"输出 dtype={out.dtype} 与输入 dtype={x.dtype} 不一致"}
    out32 = out.detach().to(torch.float32)
    if not bool(torch.isfinite(out32).all()):
        return {"ok": False, "stage": "numerical", "detail": "输出包含 NaN/Inf（未做减最大值等数值稳定化）"}
    row_sums = out32.reshape(-1, out32.shape[-1]).sum(dim=-1)
    if not bool(torch.allclose(row_sums, torch.ones_like(row_sums), rtol=2e-3, atol=2e-4)):
        return {
            "ok": False,
            "stage": "numerical",
            "detail": f"softmax 行和不为 1（min={float(row_sums.min()):.6g}, max={float(row_sums.max()):.6g}）",
        }
    return None


# ---------------------------------------------------------------------------
# pytest: 纯 PyTorch oracle（CPU 可跑的独立性质测试，不 import reference）
# ---------------------------------------------------------------------------
def _next_power_of_2(n: int) -> int:
    return 1 if n <= 1 else 2 ** (n - 1).bit_length()


def _padded_softmax_oracle(x: torch.Tensor, other: float) -> torch.Tensor:
    """用纯 PyTorch 复刻 kernel 的 next_power_of_2 填充 + mask + 减最大值语义。"""
    x2 = x.detach().reshape(-1, x.shape[-1]).to(torch.float32)
    n_rows, n_cols = x2.shape
    block = _next_power_of_2(n_cols)
    padded = torch.full((n_rows, block), other, dtype=torch.float32)
    padded[:, :n_cols] = x2
    row_max = padded.max(dim=1, keepdim=True).values
    numerator = torch.exp(padded - row_max)
    denominator = numerator.sum(dim=1, keepdim=True)
    return (numerator / denominator)[:, :n_cols]


def _reference():
    return load_sibling(__file__, "reference")


def _suite():
    return sys.modules[__name__]


def test_problem_id_and_case_kinds():
    assert PROBLEM_ID == "T4-02"
    kinds = {case.kind for case in CASE_SPECS}
    assert kinds == {"normal", "prime", "degenerate", "noncontiguous"}
    assert not any(case.requires_grad for case in CASE_SPECS), "本题 requires_grad=False"


def test_public_api_surface():
    reference = _reference()
    assert callable(reference.triton_fused_softmax)


def test_reference_degrades_gracefully_without_cuda():
    if torch.cuda.is_available():
        pytest.skip("本机有 CUDA，无卡降级路径不适用")
    reference = _reference()
    with pytest.raises(RuntimeError, match="requires CUDA"):
        reference.triton_fused_softmax(torch.zeros(4, 8))


def test_rows_sum_to_one_on_non_power_of_two_cols():
    x = torch.randn((37, 1300), generator=rng(1301))
    out = _padded_softmax_oracle(x, other=float("-inf"))
    torch.testing.assert_close(out.sum(dim=-1), torch.ones(37), rtol=1e-5, atol=1e-6)
    # 与"逐行直接 softmax 公式"逐元素对齐
    shifted = torch.exp(x - x.max(dim=-1, keepdim=True).values)
    expected = shifted / shifted.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-7)


def test_other_must_be_negative_infinity_not_zero():
    """演示 other=0.0 在非 2 次幂列宽下的静默错误。"""
    x = torch.randn((8, 1300), generator=rng(1302))
    correct = _padded_softmax_oracle(x, other=float("-inf"))
    wrong = _padded_softmax_oracle(x, other=0.0)
    assert torch.allclose(correct.sum(dim=-1), torch.ones(8), rtol=1e-5)
    assert not torch.allclose(correct, wrong, rtol=1e-3, atol=1e-4), "other=0.0 必须产生可观测偏差"
    assert wrong.sum(dim=-1).max().item() < 0.999, "other=0.0 会把行和压到 1 以下"


def test_max_subtraction_prevents_overflow():
    x = torch.tensor([[1e4, 0.0], [-1e4, 0.0]], dtype=torch.float32)
    # 不减最大值：exp(1e4) 溢出为 Inf -> Inf/Inf = NaN
    naive_numer = torch.exp(x)
    naive = naive_numer / naive_numer.sum(dim=-1, keepdim=True)
    assert bool(torch.isnan(naive).any()), "该用例应当能暴露未减最大值的上溢"
    stable = _padded_softmax_oracle(x, other=float("-inf"))
    assert bool(torch.isfinite(stable).all())
    torch.testing.assert_close(stable.sum(dim=-1), torch.ones(2), rtol=1e-6, atol=1e-7)


def test_zero_rows_become_uniform():
    x = torch.zeros((4, 128))
    out = _padded_softmax_oracle(x, other=float("-inf"))
    torch.testing.assert_close(out, torch.full_like(out, 1.0 / 128.0))


def test_noncontiguous_input_matches_contiguous():
    base = torch.randn((256, 64), generator=rng(1303))
    x = base.transpose(0, 1)
    assert not x.is_contiguous()
    got = _padded_softmax_oracle(x, other=float("-inf"))
    expected = _padded_softmax_oracle(x.contiguous(), other=float("-inf"))
    torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-7)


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
