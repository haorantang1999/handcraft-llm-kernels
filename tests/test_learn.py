"""Tests for the learning center: library dataset, APIs, search, progress & notes.

Run:
    python -m pytest tests/test_learn.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine import learn as learn_module  # noqa: E402
from engine.curriculum import load_problems  # noqa: E402
from engine.db import Database  # noqa: E402


# ---------------------------------------------------------------------------
# dataset / loader
# ---------------------------------------------------------------------------
def test_learning_library_counters():
    library = learn_module.get_library()
    totals = library.stats()
    assert totals["kernel"] == 24
    assert totals["hot100"] == 100
    assert totals["vlm"] == 83
    assert totals["tutorials"] >= 4
    assert totals["qa"] >= 150, f"QA bank too small: {totals['qa']}"
    assert totals["search_sections"] > 300
    assert not library.load_errors, library.load_errors


def test_every_kernel_has_a_teaching_lecture():
    problems = load_problems()
    missing = [p.id for p in problems if not (p.problem_dir / "lecture.md").is_file()]
    assert not missing, f"missing lecture.md: {missing}"
    for problem in problems:
        text = (problem.problem_dir / "lecture.md").read_text(encoding="utf-8")
        assert len(text) > 1800, f"{problem.id} lecture too short"
        assert "学习目标" in text and "静默" in text and "自测" in text


def test_catalog_has_four_categories_and_patterns():
    catalog = learn_module.get_library().catalog_payload()
    keys = [category["key"] for category in catalog["categories"]]
    assert keys == ["all", "kernel", "hot100", "vlm", "tutorials"]
    assert catalog["totals"]["items"] == 24 + 100 + 83 + catalog["totals"]["tutorials"]
    assert len(catalog["patterns"]) >= 8
    assert catalog["patterns"][0]["count"] >= 5


def test_item_details_for_each_category():
    library = learn_module.get_library()
    kernel = library.get_item("T1-03")
    assert kernel is not None
    assert kernel["lecture_md"].strip()
    assert "class CausalGQA" in kernel["reference_code"]
    assert len(kernel["buggies"]) == 2
    assert kernel["defense_qa"] and kernel["links"]["whiteboard"].startswith("/?problem=T1-03")

    hot = library.get_item("LC001")
    assert hot is not None
    assert hot["statement_md"].strip() and hot["explanation_md"].strip()
    assert "def twoSum" in hot["solution_py"]
    assert hot["starter_py"].strip()
    assert len(hot["tests"]["core"]) >= 3
    assert hot["source"]["license"] == "MIT"

    vlm = library.get_item("VLM001")
    assert vlm is not None
    assert len(vlm["answer_md"].strip()) >= 120
    assert 3 <= len(vlm["key_points"]) <= 4
    assert 1 <= len(vlm["follow_ups"]) <= 3
    assert vlm["source"]["license"] in ("GPL-3.0", "MIT")

    doc = library.get_item("DOC001")
    assert doc is not None
    assert len(doc["content_md"].strip()) > 1000


def test_item_lookup_rejects_unknown():
    library = learn_module.get_library()
    assert library.get_item("LC9999") is None
    assert library.get_item("NOPE") is None


# ---------------------------------------------------------------------------
# QA bank / search
# ---------------------------------------------------------------------------
def test_qa_bank_categories_and_vlm_entries():
    payload = learn_module.get_library().qa_payload()
    assert payload["total"] >= 150
    categories = {category["key"] for category in payload["categories"]}
    assert {"all", "vlm", "kernel", "hot100", "general"}.issubset(categories)
    questions = [item["question"] for item in payload["items"]]
    assert any("多模态" in question for question in questions)
    # every QA entry has an answer; kernel entries carry the calculation
    for item in payload["items"]:
        assert item["question"].strip()
        assert len(item["answer"].strip()) >= 30
        if item["id"].startswith("QA-T1-03"):
            assert "核算过程" in item["answer"]


def test_qa_search_and_category_filter():
    library = learn_module.get_library()
    result = library.qa_payload("KV Cache 显存", "kernel", 50)
    assert result["total"] >= 1
    assert all(item["category"] == "kernel" for item in result["items"])
    vlm = library.qa_payload("", "vlm", 200)
    assert vlm["total"] == 83


def test_ask_knowledge_search_returns_item_links():
    library = learn_module.get_library()
    result = library.ask("GQA 的 KV Cache 怎么算", limit=5)
    assert result["results"], "knowledge search returned nothing"
    top = result["results"][0]
    for key in ("item_id", "item_category", "item_title", "heading", "snippet", "score", "item_url"):
        assert key in top
    assert top["item_url"].startswith("/learn?item=")
    assert library.ask("")["results"] == []


def test_item_search_matches_title_and_tags():
    library = learn_module.get_library()
    result = library.search_items("两数之和", "hot100", 10)
    assert any(item["id"] == "LC001" for item in result["items"])
    vlm = library.search_items("ViT", "vlm", 20)
    assert vlm["total"] >= 1


def test_hot100_faq_parser():
    sample = """# 两数之和

## 一句话思路
哈希表。

## 面试追问

- **问**：为什么先查后存？
  **答**：避免同一个元素使用两次。
- **问**：时间复杂度？
  **答**：O(n)。

## 关联题目与模板
- LC167
"""
    pairs = learn_module._extract_hot100_faq(sample)
    assert len(pairs) == 2
    assert pairs[0]["question"] == "为什么先查后存？"
    assert "同一个元素" in pairs[0]["answer"]
    assert pairs[1]["question"] == "时间复杂度？"


# ---------------------------------------------------------------------------
# database: learning progress & notes
# ---------------------------------------------------------------------------
def test_learn_progress_and_notes_db(tmp_path):
    db = Database(tmp_path / "learn.db")
    progress = db.set_learn_progress("LC001", learned=True, favorite=True)
    assert progress["learned"] and progress["favorite"]
    progress = db.set_learn_progress("LC001", learned=False)
    assert not progress["learned"] and progress["favorite"]
    viewed = db.record_learn_view("LC001")
    assert viewed["view_count"] == 1
    assert db.learn_progress_all()["LC001"]["favorite"] is True

    note = db.add_qa_note("为什么先查后存？", note="避免重复使用同一元素", item_id="LC001", category="我的提问")
    assert note["resolved"] is False
    note = db.update_qa_note(note["id"], resolved=True, note="已理解")
    assert note["resolved"] is True and note["note"] == "已理解"
    assert len(db.list_qa_notes()) == 1
    assert db.delete_qa_note(note["id"]) is True
    assert db.delete_qa_note(note["id"]) is False
    db.reset()
    assert db.learn_progress_all() == {}


# ---------------------------------------------------------------------------
# hot100 runner (reference + failure modes)
# ---------------------------------------------------------------------------
def test_hot100_runner_reference_and_candidate_modes():
    from engine.leet_runner import run_hot100

    reference = run_hot100("LC001", mode="reference", timeout_sec=10)
    assert reference["verdict"] == "PASSED", reference
    assert reference["passed"] is True
    assert reference["passed_count"] == reference["total"]
    assert reference["total"] >= 3
    assert reference["cases"][0]["index"] == 0

    wrong = run_hot100("LC001", code="def twoSum(nums, target):\n    return [0, 0]\n", mode="candidate", timeout_sec=10)
    assert wrong["verdict"] == "WRONG_ANSWER"
    assert wrong["passed_count"] < wrong["total"]

    runtime = run_hot100("LC001", code="def twoSum(nums, target):\n    raise RuntimeError('boom')\n", mode="candidate")
    assert runtime["verdict"] == "RUNTIME_ERROR"
    assert any(case["error"] for case in runtime["cases"])

    missing = run_hot100("LC999", mode="reference")
    assert missing["verdict"] == "NOT_FOUND"


# ---------------------------------------------------------------------------
# HTTP API (TestClient)
# ---------------------------------------------------------------------------
@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from engine.server import app

    with TestClient(app) as test_client:
        yield test_client


def test_http_learn_catalog_and_items(client):
    catalog = client.get("/api/learn/catalog")
    assert catalog.status_code == 200
    payload = catalog.json()
    assert payload["totals"]["kernel"] == 24
    assert payload["totals"]["hot100"] == 100
    assert payload["totals"]["vlm"] == 83
    assert all("progress" in item for item in payload["items"])

    for item_id in ("T1-03", "LC001", "VLM001", "DOC001"):
        response = client.get(f"/api/learn/item/{item_id}")
        assert response.status_code == 200, item_id
        assert response.json()["id"] == item_id
    assert client.get("/api/learn/item/NOPE").status_code == 404


def test_http_learn_qa_ask_search(client):
    qa = client.get("/api/learn/qa", params={"category": "vlm", "limit": 10})
    assert qa.status_code == 200 and qa.json()["total"] == 83
    ask = client.get("/api/learn/ask", params={"q": "GQA KV Cache"})
    assert ask.status_code == 200 and ask.json()["results"]
    search = client.get("/api/learn/search", params={"q": "两数之和"})
    assert search.status_code == 200 and search.json()["total"] >= 1


def test_http_learn_progress_and_notes_roundtrip(client):
    from engine.db import get_db

    db = get_db()
    # keep the real DB clean: snapshot and restore the affected rows
    try:
        response = client.post("/api/learn/progress", json={"item_id": "LC001", "learned": True, "favorite": True})
        assert response.status_code == 200
        assert response.json()["progress"]["learned"] is True
        progress = client.get("/api/learn/progress").json()["items"]
        assert progress["LC001"]["favorite"] is True

        created = client.post(
            "/api/learn/notes",
            json={"question": "测试提问：为什么先查后存？", "note": "测试笔记", "item_id": "LC001", "category": "我的提问"},
        )
        assert created.status_code == 200
        note_id = created.json()["note"]["id"]
        notes = client.get("/api/learn/notes").json()["notes"]
        assert any(note["id"] == note_id for note in notes)
        patched = client.patch(f"/api/learn/notes/{note_id}", json={"resolved": True, "note": "已解决"})
        assert patched.status_code == 200 and patched.json()["note"]["resolved"] is True
        deleted = client.delete(f"/api/learn/notes/{note_id}")
        assert deleted.status_code == 200 and deleted.json()["ok"] is True
        assert client.delete(f"/api/learn/notes/{note_id}").status_code == 404
    finally:
        db.set_learn_progress("LC001", learned=False, favorite=False)
        for note in db.list_qa_notes():
            if note["question"].startswith("测试提问"):
                db.delete_qa_note(note["id"])


def test_http_learn_run_modes(client):
    reference = client.post("/api/learn/run", json={"problem_id": "LC001", "mode": "reference"})
    assert reference.status_code == 200
    assert reference.json()["verdict"] == "PASSED"

    candidate = client.post(
        "/api/learn/run",
        json={"problem_id": "LC001", "mode": "candidate", "code": "def twoSum(nums, target):\n    return [0, 0]\n"},
    )
    assert candidate.status_code == 200
    assert candidate.json()["verdict"] == "WRONG_ANSWER"

    bad_mode = client.post("/api/learn/run", json={"problem_id": "LC001", "mode": "candidate"})
    assert bad_mode.status_code == 422
    missing = client.post("/api/learn/run", json={"problem_id": "LC999", "mode": "reference"})
    assert missing.status_code == 200
    assert missing.json()["verdict"] == "NOT_FOUND"


def test_http_learn_page(client):
    page = client.get("/learn")
    assert page.status_code == 200
    body = page.text
    for marker in (
        "/static/learn.css",
        "/static/learn.js",
        "/vendor/marked/marked.min.js",
        "/vendor/katex/katex.min.js",
        "/vendor/monaco/vs/loader.js",
    ):
        assert marker in body, f"/learn page missing {marker}"
    assert "http://" not in body.replace("http://www.w3.org", "")  # no external CDN


def test_main_page_links_to_learning_center(client):
    home = client.get("/")
    assert home.status_code == 200
    assert 'href="/learn"' in home.text
