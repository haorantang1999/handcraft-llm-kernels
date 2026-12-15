"""T2-01 · 自动化测试套件：SFT shift 交叉熵的形状 / 掩码 / 数值稳定性边界。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. logits[..., :-1, :] 与 labels[..., 1:] 错位对齐（构造"标签泄露"对照）
  2. 全部 token 被 ignore 时精确返回 0.0（无 0/0 NaN）
  3. logits 含 ±1000 极值时不出 Inf / NaN
  4. 分母是有效 token 数而不是 B*(S-1)
  5. 非连续 logits / labels 输入

CASE_SPECS 由四重门禁判题引擎消费（Gate 2/3）；pytest 函数是独立的性质测试。
"""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import pytest
import torch

from engine.harness import CaseSpec, load_sibling, rand, randn, rng, run_case

PROBLEM_ID = "T2-01"

_CASE_CFG = {
    "normal_shift_aligned": dict(
        batch=2, seq=16, vocab=32, ignore_ratio=0.0, extreme=False, noncontig=False, all_ignore_sample=False
    ),
    "prime_partial_ignore": dict(
        batch=2, seq=37, vocab=53, ignore_ratio=0.55, extreme=False, noncontig=False, all_ignore_sample=True
    ),
    "degenerate_all_ignore": dict(
        batch=2, seq=9, vocab=16, ignore_ratio=1.0, extreme=False, noncontig=False, all_ignore_sample=False
    ),
    "degenerate_extreme_logits": dict(
        batch=2, seq=11, vocab=24, ignore_ratio=0.3, extreme=True, noncontig=False, all_ignore_sample=False
    ),
    "noncontiguous_view": dict(
        batch=3, seq=13, vocab=40, ignore_ratio=0.2, extreme=False, noncontig=True, all_ignore_sample=False
    ),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_shift_aligned",
        kind="normal",
        seed=201_001,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=True,
        note="B=2,S=16,V=32 全监督（无 ignore）：分母 = B*(S-1)，验证 shift 对齐 + 反向梯度",
    ),
    CaseSpec(
        name="prime_partial_ignore",
        kind="prime",
        seed=201_002,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=True,
        note="B=2,S=37,V=53，55% 位置为 -100 且整条样本被 ignore：分母必须是有效 token 数",
    ),
    CaseSpec(
        name="degenerate_all_ignore",
        kind="degenerate",
        seed=201_003,
        rtol=1e-6,
        atol=1e-7,
        requires_grad=False,
        note="全部 labels = -100：必须精确返回 0.0，不能出现 0/0 NaN",
    ),
    CaseSpec(
        name="degenerate_extreme_logits",
        kind="degenerate",
        seed=201_004,
        rtol=1e-4,
        atol=1e-3,
        requires_grad=False,
        note="logits 每行注入 +1000 / -1000 极值：未先减 max 的手写 logsumexp 会溢出为 Inf",
    ),
    CaseSpec(
        name="noncontiguous_view",
        kind="noncontiguous",
        seed=201_005,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=True,
        note="logits 由 [B,V,S].transpose(1,2) 构造的非连续 view，必须直接处理",
    ),
]


def _build_logits(cfg: dict, seed: int) -> torch.Tensor:
    batch, seq, vocab = cfg["batch"], cfg["seq"], cfg["vocab"]
    if cfg["noncontig"]:
        # [B, V, S] -> transpose(1, 2) 得到非连续 [B, S, V]
        logits = randn((batch, vocab, seq), seed, scale=0.8).transpose(1, 2)
    else:
        logits = randn((batch, seq, vocab), seed, scale=0.8)
    if cfg["extreme"]:
        logits = logits.clone()
        # 每一行都同时包含 +1000 与 -1000，逼出 "未减 max 直接 exp" 的溢出。
        logits[..., 0] = 1000.0
        logits[..., 1] = -1000.0
    return logits


def _build_labels(cfg: dict, seed: int) -> torch.Tensor:
    batch, seq, vocab = cfg["batch"], cfg["seq"], cfg["vocab"]
    ratio = cfg["ignore_ratio"]
    if ratio >= 1.0:
        return torch.full((batch, seq), -100, dtype=torch.int64)
    if cfg["noncontig"]:
        # 在 [S, B] 布局里加掩码再 transpose，保持 labels 为非连续 view。
        tokens_t = torch.randint(0, vocab, (seq, batch), generator=rng(seed + 17))
        mask_t = rand((seq, batch), seed + 29) < ratio
        labels = tokens_t.masked_fill(mask_t, -100).transpose(0, 1)
    else:
        tokens = torch.randint(0, vocab, (batch, seq), generator=rng(seed + 17))
        mask = rand((batch, seq), seed + 29) < ratio
        labels = tokens.masked_fill(mask, -100)
    if cfg["all_ignore_sample"]:
        labels[-1] = -100
    return labels


def make_inputs(case: CaseSpec) -> dict:
    cfg = _CASE_CFG[case.name]
    logits = _build_logits(cfg, case.seed)
    labels = _build_labels(cfg, case.seed)
    if case.requires_grad:
        logits = logits.detach().clone().requires_grad_(True)
    if cfg["noncontig"]:
        assert not logits.is_contiguous(), "noncontiguous case must feed a non-contiguous tensor"
    return {
        "logits": logits,
        "labels": labels,
        "ignore_index": -100,
        "seed": case.seed,
    }


def make_entry(impl, inputs: dict):
    return SimpleNamespace(fn=impl.causal_sft_loss)


def forward(entry, inputs: dict):
    return entry.fn(inputs["logits"], inputs["labels"], inputs["ignore_index"])


def post_check(candidate, reference, case: CaseSpec, ctx: dict) -> dict | None:
    """输出结构 / 有限性 / 分母语义这些"张量值之外"的契约。"""
    out = ctx["out"]
    if not isinstance(out, torch.Tensor):
        return {"ok": False, "stage": "shape", "detail": f"loss 必须是 Tensor，got {type(out).__name__}"}
    if tuple(out.shape) != ():
        return {"ok": False, "stage": "shape", "detail": f"loss 必须是 0-dim 标量，got shape {list(out.shape)}"}
    if out.dtype != torch.float32:
        return {"ok": False, "stage": "shape", "detail": f"loss dtype 必须是 float32，got {out.dtype}"}

    value = float(out.detach())
    if not math.isfinite(value):
        return {"ok": False, "stage": "numerical", "detail": f"loss 出现 NaN/Inf（case={case.name}）"}
    if value < 0.0:
        return {"ok": False, "stage": "numerical", "detail": f"交叉熵 loss 不能为负，got {value}"}

    labels = ctx["inputs"]["labels"]
    ignore_index = ctx["inputs"]["ignore_index"]
    valid_count = int(labels[:, 1:].ne(ignore_index).sum().item())
    if valid_count == 0:
        if abs(value) > 0.0:
            return {
                "ok": False,
                "stage": "numerical",
                "detail": f"全部 token 被 ignore 时必须精确返回 0.0，got {value}",
            }
        return None

    if value <= 0.0:
        return {"ok": False, "stage": "numerical", "detail": f"存在有效 token 时 loss 必须 > 0，got {value}"}
    if ctx["inputs"]["logits"].requires_grad and not out.requires_grad:
        return {
            "ok": False,
            "stage": "grad",
            "detail": "loss 与 logits 的计算图断开（requires_grad=False），无法反向传播",
        }
    return None


# ---------------------------------------------------------------------------
# pytest: independent property tests
# ---------------------------------------------------------------------------
def _reference():
    return load_sibling(__file__, "reference")


def _suite():
    return sys.modules[__name__]


def _log_softmax_manual(row: list[float]) -> list[float]:
    """纯 Python 参考：先减 max 的 log-softmax（与实现无关的独立算法）。"""
    top = max(row)
    log_denom = math.log(sum(math.exp(value - top) for value in row)) + top
    return [value - log_denom for value in row]


def test_reference_case_matrix_is_self_consistent():
    reference = _reference()
    for case in CASE_SPECS:
        outcome = run_case(reference, reference, _suite(), case)
        assert outcome["ok"], f"reference failed case {case.name}: {outcome['detail']}"


def test_shift_alignment_matches_manual_causal_ce():
    """位置 t-1 的 logits 必须预测位置 t 的 label（不能出现标签泄露）。"""
    reference = _reference()
    logits = torch.tensor(
        [
            [
                [2.0, 0.0, -1.0],
                [0.0, 2.0, 1.0],
                [-2.0, 1.0, 3.0],
                [1.0, 1.0, 1.0],
            ]
        ]
    )
    labels = torch.tensor([[2, 0, 1, 2]])
    loss = reference.causal_sft_loss(logits, labels)

    first = -_log_softmax_manual([2.0, 0.0, -1.0])[labels[0, 1].item()]
    second = -_log_softmax_manual([0.0, 2.0, 1.0])[labels[0, 2].item()]
    third = -_log_softmax_manual([-2.0, 1.0, 3.0])[labels[0, 3].item()]
    expected = (first + second + third) / 3.0
    torch.testing.assert_close(loss, torch.tensor(expected), rtol=1e-6, atol=1e-7)

    # 若把 shift 写反（位置 t 预测自身），结果会是另一组均值，必须能被区分开。
    unshifted = sum(
        -_log_softmax_manual(row)[target]
        for row, target in zip(
            [[2.0, 0.0, -1.0], [0.0, 2.0, 1.0], [-2.0, 1.0, 3.0], [1.0, 1.0, 1.0]],
            [2, 0, 1, 2],
        )
    ) / 4.0
    assert abs(float(loss) - unshifted) > 1e-3, "shift 错位后 loss 应与泄露版本明显不同"


def test_denominator_is_valid_token_count_not_total_positions():
    """构造"部分样本全 ignore"的场景：分母必须只算有效 token。"""
    reference = _reference()
    generator = rng(7331)
    logits = torch.randn((2, 6, 5), generator=generator, dtype=torch.float32)
    labels = torch.tensor(
        [
            [0, 1, 2, 3, 4, 0],
            [-100, -100, -100, -100, -100, -100],
        ]
    )
    full = reference.causal_sft_loss(logits, labels)
    only_valid = reference.causal_sft_loss(logits[:1], labels[:1])
    torch.testing.assert_close(full, only_valid, rtol=1e-6, atol=1e-7)

    # 与"误用 B*(S-1) 做分母"的结果必须不同（否则本测试无法区分静默 bug）。
    manual_rows = [_log_softmax_manual(logits[0, t].tolist()) for t in range(5)]
    nll_sum = sum(-manual_rows[t][int(labels[0, t + 1])] for t in range(5))
    wrong = nll_sum / (2 * 5)
    assert abs(float(full) - wrong) > 1e-3


def test_all_ignore_returns_exactly_zero():
    reference = _reference()
    logits = torch.zeros((2, 4, 7))
    logits[0, 0, 0] = 1000.0
    logits[1, -1, -1] = -1000.0
    labels = torch.full((2, 4), -100, dtype=torch.int64)
    loss = reference.causal_sft_loss(logits, labels)
    assert float(loss) == 0.0
    assert torch.isfinite(loss)


def test_extreme_logits_do_not_overflow():
    """±1000 极值下必须有限，且与解析值对齐（检查先减 max 的手写 logsumexp）。"""
    reference = _reference()
    logits = torch.tensor([[[1000.0, 0.0, -1000.0], [0.0, 1000.0, -1000.0]]])
    labels = torch.tensor([[1, 2]])
    loss = reference.causal_sft_loss(logits, labels)
    assert torch.isfinite(loss), "extreme logits produced non-finite loss"

    # 位置 0 的 logits 预测 labels[0,1]=2 -> LSE(1000,0,-1000)=1000, target=-1000 => 2000
    expected = 2000.0
    torch.testing.assert_close(loss, torch.tensor(expected), rtol=1e-6, atol=1e-3)


def test_noncontiguous_input_matches_contiguous():
    reference = _reference()
    generator = rng(4242)
    base = torch.randn((2, 13, 9), generator=generator, dtype=torch.float32)
    noncontig = base.transpose(1, 2)  # [B, S=9, V=13]
    assert not noncontig.is_contiguous()
    labels = torch.randint(0, 13, (2, 9), generator=rng(5151))

    out_noncontig = reference.causal_sft_loss(noncontig, labels)
    out_plain = reference.causal_sft_loss(noncontig.contiguous(), labels)
    torch.testing.assert_close(out_noncontig, out_plain, rtol=1e-6, atol=1e-7)


def test_gradients_are_finite_and_reach_every_valid_logit():
    reference = _reference()
    generator = rng(99)
    logits = torch.randn((2, 8, 11), generator=generator, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, 11, (2, 8), generator=rng(100))
    loss = reference.causal_sft_loss(logits, labels)
    assert loss.requires_grad
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    # 序列最后一个位置不参与预测，其梯度必须为 0（shift 的边界语义）。
    assert torch.count_nonzero(logits.grad[:, -1, :]) == 0


def test_loss_dtype_and_shape_contract():
    reference = _reference()
    logits = torch.randn((1, 3, 4), generator=rng(7))
    labels = torch.randint(0, 4, (1, 3), generator=rng(8))
    loss = reference.causal_sft_loss(logits, labels)
    assert isinstance(loss, torch.Tensor)
    assert loss.dtype == torch.float32
    assert tuple(loss.shape) == ()


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
