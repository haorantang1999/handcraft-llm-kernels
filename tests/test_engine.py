"""Unit + integration tests for the four-gate engine itself.

Run:
    python -m pytest tests -q
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine import ast_guard  # noqa: E402
from engine.curriculum import load_problems, load_tracks, validate_assets  # noqa: E402
from engine.db import Database, sm2_update  # noqa: E402
from engine.harness import CaseSpec, compare_outputs, validate_suite  # noqa: E402


# ---------------------------------------------------------------------------
# curriculum
# ---------------------------------------------------------------------------
def test_manifest_has_24_problems_and_5_tracks():
    problems = load_problems()
    tracks = load_tracks()
    assert len(problems) == 24, f"expected 24 problems, got {len(problems)}"
    assert [track.id for track in tracks] == ["T0", "T1", "T2", "T3", "T4"]
    expected = {"T0": 4, "T1": 7, "T2": 5, "T3": 4, "T4": 4}
    assert {track.id: len(track.problems) for track in tracks} == expected


def test_every_problem_has_declared_banned_calls_and_edges():
    for problem in load_problems():
        assert problem.title, problem.id
        assert problem.signature, problem.id
        assert len(problem.edge_cases) >= 1, problem.id
        assert len(problem.silent_bugs) == 2, problem.id
        assert len(problem.defense_questions) >= 1, problem.id
        if problem.requires_cuda:
            assert problem.track == "T4", problem.id
        assert problem.timeout_sec in (15, 40)


def test_curriculum_assets_are_complete():
    issues = validate_assets()
    missing = [issue for issue in issues if ": missing " in issue]
    assert not missing, "missing problem assets:\n" + "\n".join(missing)
    assert not issues, "asset problems:\n" + "\n".join(issues)


# ---------------------------------------------------------------------------
# Gate 1 · AST guard
# ---------------------------------------------------------------------------
def test_ast_guard_blocks_banned_calls():
    banned = ["F.scaled_dot_product_attention", "nn.MultiheadAttention", "heapq", "torch.topk"]
    samples = [
        "import torch.nn.functional as F\nF.scaled_dot_product_attention(q,k,v)",
        "import torch.nn.functional as F\nF.scaled_dot_product_attention(q,k,v, is_causal=True)",
        "import torch\nfrom torch.nn.functional import scaled_dot_product_attention as sdpa\nsdpa(q,k,v)",
        "import torch.nn.functional as F\nF.scaled_dot_product_attention(q,k,v)",
        "import torch.nn as nn\nm = nn.MultiheadAttention(4, 2)",
        "import heapq\nheapq.nlargest(5, xs)",
        "from heapq import nlargest\nnlargest(5, xs)",
        "import torch\nscores.topk(5)",
        "import torch\nx = torch.topk(scores, 5)",
    ]
    for code in samples:
        report = ast_guard.scan_code(code, banned)
        assert not report.ok, f"should have been blocked:\n{code}"
        assert report.violations, code


def test_ast_guard_resolves_aliases_and_full_paths():
    banned = ["F.rms_norm", "nn.RMSNorm", "F.silu"]
    blocked = [
        "from torch.nn import functional as F\nF.rms_norm(x, w)",
        "import torch.nn.functional as F\ntorch.nn.functional.rms_norm(x, w)",
        "from torch.nn import functional as F\nF.silu(gate)",
        "import torch.nn as nn\nlayer = nn.RMSNorm(64)",
    ]
    for code in blocked:
        assert not ast_guard.scan_code(code, banned).ok, code


def test_ast_guard_no_false_positive_on_user_methods():
    banned = ["F.rms_norm", "nn.RMSNorm", "F.silu", "heapq"]
    clean = [
        "class Block:\n    def rms_norm(self, x):\n        return x\nb = Block()\nb.rms_norm(x)",
        "def silu(x):\n    return x * x.sigmoid()\n\nsilu(x)",
        "import torch\nx = torch.sigmoid(gate) * gate",
        "import torch\nvalues, indices = torch.max(logits, dim=-1)",
    ]
    for code in clean:
        report = ast_guard.scan_code(code, banned)
        assert report.ok, f"false positive for {code!r}: {[v.name for v in report.violations]}"


def test_ast_guard_sandbox_rules_and_syntax_error():
    report = ast_guard.scan_code("import subprocess\nsubprocess.run(['ls'])", [])
    assert not report.ok and report.violations[0].banned_by == "sandbox"
    syntax = ast_guard.scan_code("def f(:\n    pass", [])
    assert syntax.syntax_error is not None


def test_starter_reference_buggy_are_ast_clean():
    for problem in load_problems():
        # test_suite.py is intentionally exempt from Gate 1: its independent
        # pytest oracle may legitimately reference the banned high-level API.
        for path in (problem.starter_path, problem.reference_path, *problem.buggy_paths):
            if not path.is_file():
                pytest.skip(f"{problem.id}: {path.name} not generated yet")
            report = ast_guard.scan_code(path.read_text(encoding="utf-8"), problem.banned_calls)
            assert report.ok, f"{problem.id}/{path.name} violates Gate1: {[v.to_dict() for v in report.violations]}"
            ast.parse(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------
def test_compare_outputs_detects_shape_dtype_and_numerical_errors():
    import torch

    assert compare_outputs(torch.zeros(2, 3), torch.zeros(2, 3))["ok"]
    shape = compare_outputs(torch.zeros(2, 4), torch.zeros(2, 3))
    assert not shape["ok"] and shape["stage"] == "shape"
    dtype = compare_outputs(torch.zeros(2, 3, dtype=torch.float16), torch.zeros(2, 3))
    assert not dtype["ok"] and dtype["stage"] == "shape"
    numerical = compare_outputs(torch.ones(2, 3), torch.zeros(2, 3))
    assert not numerical["ok"] and numerical["stage"] == "numerical"
    assert numerical["max_abs_diff"] == pytest.approx(1.0)


def test_compare_outputs_detects_nonfinite_candidate_values():
    """Regression: NaN/Inf from the candidate must never pass Gate 3."""
    import torch

    reference = torch.ones(2, 3)
    for bad_value in (float("nan"), float("inf"), float("-inf")):
        candidate = reference.clone()
        candidate[0, 1] = bad_value
        result = compare_outputs(candidate, reference)
        assert not result["ok"], f"{bad_value} must be rejected"
        assert result["stage"] == "numerical"
        assert result["max_abs_diff"] == float("inf")
    # NaN vs NaN in the same position is treated as an aligned (both-broken) output.
    both_nan = torch.full((2, 2), float("nan"))
    assert compare_outputs(both_nan.clone(), both_nan.clone())["ok"]


def test_case_spec_validates_kind():
    with pytest.raises(ValueError):
        CaseSpec(name="x", kind="not-a-kind", seed=1)
    spec = CaseSpec(name="normal", kind="normal", seed=42)
    assert spec.rtol > 0


def test_validate_suite_rejects_incomplete_suites():
    import types

    suite = types.SimpleNamespace(PROBLEM_ID="T9-99", CASE_SPECS=[CaseSpec("a", "normal", 1)])
    issues = validate_suite(suite, "T9-99")
    assert any("kind" in issue for issue in issues)
    assert any("make_inputs" in issue for issue in issues)


def test_loose_suite_passes_contract():
    import types

    from engine.harness import CASE_KINDS

    specs = [CaseSpec(f"case_{kind}", kind, seed=7 + index) for index, kind in enumerate(CASE_KINDS)]
    suite = types.SimpleNamespace(
        PROBLEM_ID="T0-00",
        CASE_SPECS=specs,
        make_inputs=lambda case: {},
        make_entry=lambda impl, inputs: impl,
        forward=lambda entry, inputs: 0,
    )
    assert validate_suite(suite, "T0-00", requires_grad=False) == []


# ---------------------------------------------------------------------------
# SM-2 / database
# ---------------------------------------------------------------------------
def test_sm2_progression_and_lapse():
    efactor, interval, repetitions = 2.5, 0, 0
    efactor, interval, repetitions = sm2_update(efactor, interval, repetitions, 5)
    assert (interval, repetitions) == (1, 1)
    efactor, interval, repetitions = sm2_update(efactor, interval, repetitions, 5)
    assert (interval, repetitions) == (6, 2)
    efactor, interval, repetitions = sm2_update(efactor, interval, repetitions, 5)
    assert interval >= 6 and repetitions == 3
    # quality < 3 resets the repetition chain and schedules tomorrow
    _ef, interval, repetitions = sm2_update(efactor, interval, repetitions, 2)
    assert interval == 1 and repetitions == 0
    assert efactor >= 1.3


def test_database_attempts_mastery_and_due_reviews(tmp_path):
    db = Database(tmp_path / "progress.db")
    attempt_id = db.record_attempt("T1-01", "handcraft", "PASSED", 321, "code", max_abs_diff=0.0)
    assert attempt_id > 0
    mastery = db.mastery_row("T1-01")
    assert mastery is not None
    assert mastery["handcraft_passed"] == 1
    assert mastery["best_time_sec"] == 321
    review = db.schedule_review("T1-01", "fluent")
    assert review["interval_days"] == 1 and review["next_review_at"]
    assert db.due_reviews() == []
    stats = db.stats()
    assert stats["total_attempts"] == 1 and stats["total_passed"] == 1
    assert stats["solved_handcraft"] == 1
    db.record_attempt("T2-01", "bug_hunt_1", "NUMERICAL_FAIL", 90, "code")
    assert db.stats()["verdicts"]["NUMERICAL_FAIL"] == 1
    db.reset()
    assert db.stats()["total_attempts"] == 0


def test_judge_runner_reference_and_buggy(tmp_path):
    """End-to-end: real subprocess judge on the exemplar problem."""
    from engine.judge_runner import JudgeOptions, judge_buggy, judge_reference

    problem = load_problems()[0]
    if not problem.reference_path.is_file():
        pytest.skip("assets not generated yet")
    options = JudgeOptions(benchmark=False)
    reference = judge_reference("T1-01", options)
    assert reference["verdict"] == "PASSED", reference.get("error_summary")
    assert reference["gates"]["gate1"]["status"] == "PASS"
    assert reference["gates"]["gate2"]["status"] == "PASS"
    assert reference["gates"]["gate3"]["status"] == "PASS"
    for variant in (1, 2):
        buggy = judge_buggy("T1-01", variant, options)
        assert buggy["verdict"] in ("SHAPE_ERROR", "NUMERICAL_FAIL", "GRAD_FAIL"), buggy["verdict"]


def test_judge_blocks_forbidden_api():
    from engine.judge_runner import JudgeOptions, judge_code

    code = (
        "import torch\nimport torch.nn.functional as F\n\n"
        "def f(x, w):\n    return F.rms_norm(x, w)\n"
    )
    result = judge_code("T1-01", code, "handcraft", None, JudgeOptions(benchmark=False))
    assert result["verdict"] == "FORBIDDEN_API"
    assert result["gates"]["gate1"]["violations"]


def test_judge_timeout_is_enforced():
    from engine.judge_runner import JudgeOptions, judge_code

    code = "import time\n\nwhile True:\n    time.sleep(0.05)\n"
    result = judge_code("T1-01", code, "handcraft", None, JudgeOptions(benchmark=False, timeout_sec=1))
    assert result["verdict"] in ("TIMEOUT", "RUNTIME_ERROR", "FORBIDDEN_API")


def test_selfcheck_report_schema(tmp_path):
    report_path = REPO_ROOT / "data" / "selfcheck_report.json"
    if not report_path.is_file():
        pytest.skip("no self-check report yet")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["totals"]["problems"] == 24
    assert report["totals"]["buggy_total"] == 48


def test_buggy_sources_are_sanitized_for_learner_display():
    """Bug-hunt mode must never leak the injected root cause."""
    from engine.judge_runner import read_source
    from engine.sanitize import sanitize_buggy_source

    checked = 0
    for problem in load_problems():
        for key in ("buggy_1", "buggy_2"):
            if not (problem.problem_dir / f"{key}.py").is_file():
                continue
            raw = read_source(problem, key)
            sanitized = sanitize_buggy_source(raw, problem.id)
            assert sanitized != raw, f"{problem.id}/{key}: sanitizer did nothing"
            for marker in ("BUG:", "根因", "静默 Bug 变体", "注入"):
                assert marker not in sanitized, f"{problem.id}/{key} still leaks {marker!r}"
            ast.parse(sanitized)  # must remain syntactically valid Python
            ast.parse(raw)
            checked += 1
    assert checked == 48, f"expected 48 buggy variants, checked {checked}"
