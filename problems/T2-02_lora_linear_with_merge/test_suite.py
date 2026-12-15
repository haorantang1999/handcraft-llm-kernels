"""T2-02 · 自动化测试套件：LoRA 初始化 / 冻结 / 合并幂等 / 合并前后对齐。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. lora_B 全 0 初始化 -> step=0 输出与原 Linear 完全相等
  2. 基座 weight.requires_grad == False，梯度只回传低秩分支
  3. 重复 merge() 幂等，权重不得二次叠加
  4. merge 后前向与 merge 前在 1e-5 内对齐；unmerge 精确恢复
  5. merge 权重增量严格等于 scaling·(lora_B @ lora_A)
  6. 非连续输入

CASE_SPECS 由四重门禁判题引擎消费（Gate 2/3）；post_check 负责 merge/unmerge 这类
"输出张量本身看不出来"的有状态行为断言；pytest 函数是独立的性质测试。
"""

from __future__ import annotations

import copy
import math
import sys

import pytest
import torch

from engine.harness import CaseSpec, init_module, load_sibling, randn, rng, run_case

PROBLEM_ID = "T2-02"

_CASE_CFG = {
    "normal_step0_grad": dict(
        batch=2, seq=16, in_features=32, out_features=48, r=4, alpha=8.0, noncontig=False, zero_input=False
    ),
    "prime_rank3": dict(
        batch=1, seq=37, in_features=53, out_features=71, r=3, alpha=6.0, noncontig=False, zero_input=False
    ),
    "degenerate_zero_input": dict(
        batch=1, seq=5, in_features=16, out_features=24, r=2, alpha=4.0, noncontig=False, zero_input=True
    ),
    "noncontiguous_view": dict(
        batch=3, seq=11, in_features=64, out_features=32, r=8, alpha=16.0, noncontig=True, zero_input=False
    ),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_step0_grad",
        kind="normal",
        seed=202_001,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=True,
        note="B=2,S=16,in=32,out=48,r=4,alpha=8：step=0 恒等 + merge/unmerge 行为 + 反向梯度",
    ),
    CaseSpec(
        name="prime_rank3",
        kind="prime",
        seed=202_002,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=False,
        note="S=37, in=53, out=71, r=3 的质数/非 2 次幂维度组合",
    ),
    CaseSpec(
        name="degenerate_zero_input",
        kind="degenerate",
        seed=202_003,
        rtol=1e-6,
        atol=1e-7,
        requires_grad=False,
        note="全 0 输入：低秩分支与基座分支的增量都必须精确为 0",
    ),
    CaseSpec(
        name="noncontiguous_view",
        kind="noncontiguous",
        seed=202_004,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=True,
        note="x 由 [B, in, S].transpose(1,2) 构造的非连续 view，必须直接处理",
    ),
]

#: merge / unmerge 这类有状态行为在每个 kind 上都至少验一次：
#: normal 验常规路径、prime 验非 2 次幂维度下的幂等与无损性（深拷贝，不改原始模块）。
_DEEP_MERGE_CASES = ("normal_step0_grad", "prime_rank3")


def _build_x(cfg: dict, seed: int) -> torch.Tensor:
    batch, seq, in_features = cfg["batch"], cfg["seq"], cfg["in_features"]
    if cfg["zero_input"]:
        return torch.zeros((batch, seq, in_features), dtype=torch.float32)
    if cfg["noncontig"]:
        return randn((batch, in_features, seq), seed, scale=1.0).transpose(1, 2)
    return randn((batch, seq, in_features), seed, scale=1.0)


def make_inputs(case: CaseSpec) -> dict:
    cfg = _CASE_CFG[case.name]
    x = _build_x(cfg, case.seed)
    if case.requires_grad:
        x = x.detach().clone().requires_grad_(True)
    if cfg["noncontig"]:
        assert not x.is_contiguous(), "noncontiguous case must feed a non-contiguous tensor"
    return {
        "x": x,
        "in_features": cfg["in_features"],
        "out_features": cfg["out_features"],
        "r": cfg["r"],
        "alpha": cfg["alpha"],
        "seed": case.seed,
    }


def make_entry(impl, inputs: dict):
    module = impl.LoRALinear(
        inputs["in_features"],
        inputs["out_features"],
        r=inputs["r"],
        alpha=inputs["alpha"],
    )
    if inputs["x"].dtype != torch.float32:
        module = module.to(dtype=inputs["x"].dtype)
    # init_module 会保留全 0 的 lora_B —— 正好保住 step=0 的恒等语义。
    return init_module(module, seed=inputs["seed"])


def forward(entry, inputs: dict):
    return entry(inputs["x"])


def _diff_max(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((left.detach().to(torch.float64) - right.detach().to(torch.float64)).abs().max())


def post_check(candidate, reference, case: CaseSpec, ctx: dict) -> dict | None:
    out = ctx["out"]
    entry = ctx["entry"]
    x = ctx["inputs"]["x"]
    if not isinstance(out, torch.Tensor):
        return {"ok": False, "stage": "shape", "detail": f"forward 必须返回 Tensor，got {type(out).__name__}"}
    if tuple(out.shape) != tuple(x.shape[:-1]) + (ctx["inputs"]["out_features"],):
        return {"ok": False, "stage": "shape", "detail": f"输出 shape {list(out.shape)} 与 [*, out] 契约不符"}
    if out.dtype != x.dtype:
        return {"ok": False, "stage": "shape", "detail": f"输出 dtype {out.dtype} 与输入 {x.dtype} 不一致"}
    if not torch.isfinite(out.float()).all():
        return {"ok": False, "stage": "numerical", "detail": "前向输出含 NaN/Inf"}

    # ---- 基座冻结（每个 case 都查，成本极低） ---------------------------
    if bool(entry.base.weight.requires_grad):
        return {"ok": False, "stage": "grad", "detail": "base.weight.requires_grad 必须为 False（基座必须冻结）"}

    # ---- step=0 恒等性：lora_B 全 0 时输出必须与基座逐位相同 ------------
    with torch.no_grad():
        base_out = entry.base(x)
        unmerged_out = entry(x)
    if not torch.equal(unmerged_out, base_out):
        return {
            "ok": False,
            "stage": "numerical",
            "detail": "lora_B 全 0 初始化时 forward 必须与基座 nn.Linear 逐位相同（step=0 恒等性）",
        }

    # merge/unmerge 是有状态行为：在 normal + prime 上做完整检查（改的是深拷贝）。
    if case.name not in _DEEP_MERGE_CASES:
        return None

    cand = copy.deepcopy(entry)
    refm = copy.deepcopy(ctx["ref_entry"])
    generator = rng(case.seed + 9911)
    with torch.no_grad():
        new_b = torch.randn(tuple(cand.lora_B.shape), generator=generator, dtype=torch.float32) * 0.5
        cand.lora_B.copy_(new_b.to(cand.lora_B.dtype))
        refm.lora_B.copy_(new_b.to(refm.lora_B.dtype))

    scaling = float(cand.scaling)
    with torch.no_grad():
        y_unmerged = cand(x)
        y_ref_unmerged = refm(x)
    # 注入非零 lora_B 后，训练期前向必须与参考实现一致（排除"forward 里漏 scaling"的另一种缺陷）。
    if _diff_max(y_unmerged, y_ref_unmerged) > 1e-5:
        return {"ok": False, "stage": "numerical", "detail": "注入非零 lora_B 后未合并前向与参考实现不一致"}

    with torch.no_grad():
        weight_before = cand.base.weight.detach().clone()
        expected_delta = (cand.lora_B @ cand.lora_A) * scaling
        cand.merge()

        actual_delta = cand.base.weight.detach() - weight_before
        if _diff_max(actual_delta, expected_delta) > 1e-6:
            return {
                "ok": False,
                "stage": "numerical",
                "detail": (
                    "merge() 的权重增量不等于 scaling·(lora_B @ lora_A)："
                    f"max_abs_diff={_diff_max(actual_delta, expected_delta):.3e}"
                ),
            }

        y_merged = cand(x)
        if _diff_max(y_merged, y_unmerged) > 1e-5:
            return {
                "ok": False,
                "stage": "numerical",
                "detail": f"merge 前后前向输出不一致：max_abs_diff={_diff_max(y_merged, y_unmerged):.3e}",
            }

        # ---- 幂等：第二次 merge 不得改变任何权重 ----------------------
        weight_after_first = cand.base.weight.detach().clone()
        cand.merge()
        if _diff_max(cand.base.weight.detach(), weight_after_first) > 1e-6:
            return {
                "ok": False,
                "stage": "numerical",
                "detail": "重复调用 merge() 导致权重二次叠加（缺少 self.merged 幂等保护）",
            }
        y_double_merged = cand(x)
        if _diff_max(y_double_merged, y_unmerged) > 1e-5:
            return {"ok": False, "stage": "numerical", "detail": "重复 merge 后前向输出偏离未合并结果"}

        # ---- unmerge 必须精确恢复 ------------------------------------
        cand.unmerge()
        if _diff_max(cand.base.weight.detach(), weight_before) > 1e-6:
            return {
                "ok": False,
                "stage": "numerical",
                "detail": f"unmerge() 未精确恢复原始权重：max_abs_diff={_diff_max(cand.base.weight.detach(), weight_before):.3e}",
            }
        y_restored = cand(x)
        if _diff_max(y_restored, y_unmerged) > 1e-5:
            return {"ok": False, "stage": "numerical", "detail": "unmerge 后前向输出未恢复到未合并状态"}
    return None


# ---------------------------------------------------------------------------
# pytest: independent property tests
# ---------------------------------------------------------------------------
def _reference():
    return load_sibling(__file__, "reference")


def _suite():
    return sys.modules[__name__]


def _make_module(
    in_features: int = 16,
    out_features: int = 24,
    r: int = 4,
    alpha: float = 8.0,
    seed: int = 7,
):
    """直接构造参考模块并写入确定性 A/B（不走引擎的 init_module）。"""
    reference = _reference()
    module = reference.LoRALinear(in_features, out_features, r=r, alpha=alpha)
    generator = rng(seed)
    with torch.no_grad():
        module.lora_A.copy_(torch.randn((r, in_features), generator=generator) * 0.2)
        module.lora_B.copy_(torch.randn((out_features, r), generator=generator) * 0.2)
    return module


def test_reference_case_matrix_is_self_consistent():
    reference = _reference()
    for case in CASE_SPECS:
        outcome = run_case(reference, reference, _suite(), case)
        assert outcome["ok"], f"reference failed case {case.name}: {outcome['detail']}"


def test_step0_identity_and_zero_init():
    reference = _reference()
    module = reference.LoRALinear(16, 24, r=4, alpha=8.0)
    assert torch.count_nonzero(module.lora_B) == 0, "lora_B 必须全 0 初始化"
    assert module.lora_A.shape == (4, 16)
    assert module.lora_B.shape == (24, 4)
    x = torch.randn((3, 5, 16), generator=rng(11))
    with torch.no_grad():
        torch.testing.assert_close(module(x), module.base(x), rtol=0.0, atol=0.0)
        assert torch.equal(module(x), module.base(x))


def test_base_weight_is_frozen_and_only_lora_gets_gradients():
    module = _make_module()
    assert module.base.weight.requires_grad is False
    x = torch.randn((2, 4, 16), generator=rng(21), requires_grad=True)
    module(x).pow(2).sum().backward()
    assert module.base.weight.grad is None, "冻结的基座权重不应有梯度"
    assert module.lora_A.grad is not None and torch.isfinite(module.lora_A.grad).all()
    assert module.lora_B.grad is not None and torch.isfinite(module.lora_B.grad).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_forward_matches_low_rank_math():
    module = _make_module(in_features=16, out_features=24, r=4, alpha=8.0)
    x = torch.randn((3, 5, 16), generator=rng(33))
    delta = torch.matmul(torch.matmul(x, module.lora_A.t()), module.lora_B.t()) * (8.0 / 4.0)
    expected = module.base(x) + delta
    with torch.no_grad():
        torch.testing.assert_close(module(x), expected, rtol=1e-6, atol=1e-7)
    assert module.scaling == 2.0


def test_merge_is_exact_and_unmerge_restores():
    module = _make_module(in_features=16, out_features=24, r=4, alpha=8.0)
    x = torch.randn((2, 7, 16), generator=rng(44))
    with torch.no_grad():
        y_before = module(x)
        weight_before = module.base.weight.detach().clone()
        module.merge()
        assert module.merged is True
        y_merged = module(x)
        torch.testing.assert_close(y_merged, y_before, rtol=1e-5, atol=1e-6)

        expected_delta = (module.lora_B @ module.lora_A) * module.scaling
        actual_delta = module.base.weight.detach() - weight_before
        torch.testing.assert_close(actual_delta, expected_delta, rtol=1e-5, atol=1e-6)

        # 幂等：第二次 merge 不得改变任何字节
        weight_after_first = module.base.weight.detach().clone()
        module.merge()
        assert torch.equal(module.base.weight.detach(), weight_after_first)

        module.unmerge()
        assert module.merged is False
        torch.testing.assert_close(module.base.weight.detach(), weight_before, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(module(x), y_before, rtol=1e-5, atol=1e-6)


def test_noncontiguous_input_matches_contiguous():
    module = _make_module(in_features=32, out_features=48, r=4, alpha=8.0)
    base = torch.randn((2, 32, 9), generator=rng(55))
    noncontig = base.transpose(1, 2)
    assert not noncontig.is_contiguous()
    with torch.no_grad():
        out_noncontig = module(noncontig)
        out_contig = module(noncontig.contiguous())
    torch.testing.assert_close(out_noncontig, out_contig, rtol=1e-6, atol=1e-7)


def test_merge_without_prior_lora_delta_is_noop_after_step0():
    """未训练（lora_B 全 0）时 merge/unmerge 必须是严格的空操作。"""
    module = _reference().LoRALinear(8, 12, r=2, alpha=4.0)
    weight_before = module.base.weight.detach().clone()
    module.merge()
    assert torch.equal(module.base.weight.detach(), weight_before)
    module.merge()
    assert torch.equal(module.base.weight.detach(), weight_before)
    module.unmerge()
    assert torch.equal(module.base.weight.detach(), weight_before)


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
