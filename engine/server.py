"""FastAPI backend for the local ``handcraft-llm-kernels`` whiteboard (port 8765).

The server never imports user code: every ``/api/judge`` call is delegated to
:mod:`engine.judge_runner`, which executes the submission in an isolated child
process with a hard timeout.

Run:
    python -m engine.server                # http://localhost:8765
    python -m engine.server --port 9000
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import VERDICT_LABELS, __version__
from .curriculum import (
    REPO_ROOT,
    Problem,
    get_problem,
    load_problems,
    load_tracks,
    track_of,
    validate_assets,
)
from .db import QUALITY_LABELS, Database, get_db
from .envprobe import probe_environment
from .judge_runner import JudgeOptions, code_for_mode, judge_code, read_source
from .sanitize import sanitize_buggy_source
from . import learn as learn_module

WEB_DIR = REPO_ROOT / "web"
ASSETS_DIR = WEB_DIR / "assets"
VENDOR_DIR = WEB_DIR / "vendor"
MOCK_DURATION_SEC = 45 * 60


# ---------------------------------------------------------------------------
# request models
# ---------------------------------------------------------------------------
class JudgeRequest(BaseModel):
    problem_id: str = Field(min_length=2, max_length=64)
    code: str = Field(min_length=1, max_length=400_000)
    mode: str = "handcraft"
    variant: int | None = None
    duration_sec: int | None = None


class MasteryRequest(BaseModel):
    problem_id: str
    grade: str = "normal"  # rusty | normal | fluent


class SurrenderRequest(BaseModel):
    problem_id: str
    mode: str = "handcraft"
    variant: int | None = None


class LearnRunRequest(BaseModel):
    problem_id: str = Field(min_length=2, max_length=64)
    code: str | None = Field(default=None, max_length=200_000)
    mode: str = "candidate"
    timeout_sec: float | None = None


class LearnProgressRequest(BaseModel):
    item_id: str = Field(min_length=2, max_length=96)
    learned: bool | None = None
    favorite: bool | None = None


class LearnNoteCreate(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    note: str | None = Field(default=None, max_length=20_000)
    item_id: str | None = Field(default=None, max_length=96)
    category: str | None = Field(default=None, max_length=64)


class LearnNoteUpdate(BaseModel):
    question: str | None = Field(default=None, max_length=2000)
    note: str | None = Field(default=None, max_length=20_000)
    resolved: bool | None = None


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _problem_summary(problem: Problem, db: Database, due: set[str]) -> dict[str, Any]:
    row = db.mastery_row(problem.id) or {}
    return {
        "id": problem.id,
        "track": problem.track,
        "slug": problem.slug,
        "title": problem.title,
        "difficulty": problem.difficulty,
        "time_limit_min": problem.time_limit_min,
        "requires_grad": problem.requires_grad,
        "requires_cuda": problem.requires_cuda,
        "dir_name": problem.dir_name,
        "silent_bug_count": 2,
        "edge_case_count": len(problem.edge_cases),
        "assets_ready": problem.starter_path.is_file() and problem.reference_path.is_file(),
        "state": {
            "handcraft_passed": bool(row.get("handcraft_passed", 0)),
            "bughunt_passed": bool(row.get("bughunt_passed", 0)),
            "best_time_sec": row.get("best_time_sec"),
            "efactor": row.get("efactor", 2.5),
            "interval_days": row.get("interval_days", 0),
            "next_review_at": row.get("next_review_at"),
            "last_grade": row.get("last_grade"),
            "due": problem.id in due,
        },
    }


def _public_meta(problem: Problem, *, show_answers: bool = False) -> dict[str, Any]:
    meta = problem.merged_meta()
    payload = {
        "id": problem.id,
        "track": problem.track,
        "slug": problem.slug,
        "title": problem.title,
        "difficulty": problem.difficulty,
        "time_limit_min": problem.time_limit_min,
        "requires_grad": problem.requires_grad,
        "requires_cuda": problem.requires_cuda,
        "signature": problem.signature,
        "banned_calls": problem.banned_calls,
        "edge_cases": problem.edge_cases,
        "core_formula": meta.get("core_formula", ""),
        "io_contract": meta.get("io_contract", {}),
        "roofline": meta.get("roofline", ""),
        "defense_question_count": len(meta.get("defense_qa") or []),
        "mode_timers": problem.mode_timer_min,
    }
    if show_answers:
        payload["defense_qa"] = meta.get("defense_qa", [])
        payload["silent_bugs"] = meta.get("silent_bugs", [])
    return payload


def _environment_payload() -> dict[str, Any]:
    env = probe_environment()
    data = env.to_dict()
    data["asset_issues"] = validate_assets()
    return data


def _select_mock_problems(env: dict[str, Any]) -> list[Problem]:
    """1 道 Track 0 + 1 道 Track 1/2/3（有 CUDA 时可抽 Track 4）核心题。"""
    problems = [p for p in load_problems() if p.starter_path.is_file()]
    t0 = [p for p in problems if p.track == "T0"]
    pool = [p for p in problems if p.track in ("T1", "T2", "T3")]
    if env.get("cuda_available"):
        pool += [p for p in problems if p.track == "T4"]
    if len(problems) < 2:
        raise HTTPException(status_code=503, detail="可用题库资产不足 2 道，无法组卷")
    first = random.choice(t0) if t0 else random.choice(problems)
    second = random.choice(pool) if pool else random.choice(problems)
    if second.id == first.id:
        alternatives = [p for p in pool if p.id != first.id]
        if alternatives:
            second = random.choice(alternatives)
    return [first, second]


# ---------------------------------------------------------------------------
# application factory
# ---------------------------------------------------------------------------
def create_app() -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        env = probe_environment()
        print("=" * 72)
        print(" handcraft-llm-kernels · 本地无 AI 手撕算子刷题台")
        print("=" * 72)
        print(f" 题目数量 : {len(load_problems())}  |  环境: {env.gpu_label}")
        print(f" 数据库   : {get_db().path}")
        lib_totals = learn_module.get_library().stats()
        print(
            " 学习中心 : "
            f"手撕 {lib_totals['kernel']} · Hot100 {lib_totals['hot100']} · "
            f"VLM {lib_totals['vlm']} · 讲义 {lib_totals['tutorials']} · 答疑 {lib_totals['qa']}"
        )
        print(f" 浏览器打开: http://localhost:{os.environ.get('HCLK_PORT', '8765')}")
        print("=" * 72)
        yield

    app = FastAPI(title="handcraft-llm-kernels", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    db = get_db()

    # ---- health / curriculum -------------------------------------------
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        env = probe_environment()
        return {
            "status": "ok",
            "version": __version__,
            "environment": env.to_dict(),
            "problem_count": len(load_problems()),
            "asset_ready": not [i for i in validate_assets() if ": missing " in i],
        }

    @app.get("/api/curriculum")
    def curriculum() -> dict[str, Any]:
        env = probe_environment()
        due = set(db.due_reviews())
        tracks_payload = []
        for track in load_tracks():
            tracks_payload.append(
                {
                    "id": track.id,
                    "name": track.name,
                    "requires_cuda": track.requires_cuda,
                    "problems": [_problem_summary(p, db, due) for p in track.problems],
                }
            )
        return {
            "version": __version__,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "environment": env.to_dict(),
            "tracks": tracks_payload,
            "stats": db.stats(),
            "due_problems": sorted(due),
            "verdict_labels": VERDICT_LABELS,
            "quality_labels": QUALITY_LABELS,
        }

    # ---- problem payload ------------------------------------------------
    @app.get("/api/problem/{problem_id}")
    def problem_payload(problem_id: str, mode: str = "handcraft", variant: int | None = None) -> dict[str, Any]:
        try:
            problem = get_problem(problem_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        env = probe_environment()
        timer_sec = problem.mode_timer_min.get(mode, problem.mode_timer_min["handcraft"]) * 60
        if not (problem.starter_path.is_file() and problem.reference_path.is_file()):
            raise HTTPException(
                status_code=503,
                detail=f"{problem.id} 的题库资产尚未生成完毕（problems/{problem.dir_name}/）",
            )
        try:
            code, variant_norm = code_for_mode(problem, mode, variant)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=f"{problem.id} 的资产尚未生成完毕: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"无法加载题目资产: {exc}") from exc
        cuda_blocked = problem.requires_cuda and not env.cuda_available
        return {
            "problem": _public_meta(problem),
            "mode": mode,
            "variant": variant_norm,
            "timer_sec": timer_sec,
            "code": code,
            "filename": f"{problem.dir_name}.py",
            "language": "python",
            "cuda_blocked": cuda_blocked,
            "cuda_note": "当前环境无 CUDA，Track 4 提交后会按规范返回 SKIPPED_CUDA（不计失败）" if cuda_blocked else "",
            "hint_policy": {
                "reference_locked": True,
                "defense_locked": mode in ("mock", "bughunt"),
                "allow_surrender": mode != "mock",
            },
        }

    # ---- judging --------------------------------------------------------
    @app.post("/api/judge")
    async def judge(request: JudgeRequest) -> dict[str, Any]:
        try:
            problem = get_problem(request.problem_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        started = time.perf_counter()
        options = JudgeOptions(benchmark=True)
        try:
            result = await run_in_threadpool(
                judge_code, request.problem_id, request.code, request.mode, request.variant, options
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"judge crashed: {exc}") from exc
        duration = int(request.duration_sec or max(1, round(time.perf_counter() - started)))
        attempt_id = db.record_attempt(
            problem_id=problem.id,
            mode=request.mode,
            verdict=str(result.get("verdict")),
            duration_sec=duration,
            submitted_code=request.code,
            max_abs_diff=result.get("max_abs_diff"),
            error_summary=result.get("error_summary"),
        )
        mastery = db.mastery_row(problem.id) or {}
        result["attempt_id"] = attempt_id
        result["verdict_label"] = VERDICT_LABELS.get(str(result.get("verdict")), result.get("verdict"))
        result["unlocked"] = {
            "defense": result.get("verdict") == "PASSED",
            "reference_viewable": True,  # via /api/surrender
        }
        result["mastery"] = {
            "handcraft_passed": bool(mastery.get("handcraft_passed", 0)),
            "bughunt_passed": bool(mastery.get("bughunt_passed", 0)),
            "best_time_sec": mastery.get("best_time_sec"),
            "next_review_at": mastery.get("next_review_at"),
        }
        result["duration_sec"] = duration
        return result

    # ---- defense / mastery ---------------------------------------------
    @app.get("/api/defense/{problem_id}")
    def defense(problem_id: str) -> dict[str, Any]:
        try:
            problem = get_problem(problem_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        meta = problem.merged_meta()
        return {
            "problem_id": problem.id,
            "title": problem.title,
            "defense_qa": meta.get("defense_qa", []),
        }

    @app.post("/api/mastery")
    def mastery(request: MasteryRequest) -> dict[str, Any]:
        try:
            problem = get_problem(request.problem_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if request.grade not in QUALITY_LABELS and not request.grade.isdigit():
            raise HTTPException(status_code=422, detail="grade must be rusty | normal | fluent")
        schedule = db.schedule_review(problem.id, request.grade)
        return {"problem_id": problem.id, "mastery": schedule, "label": QUALITY_LABELS.get(request.grade, request.grade)}

    # ---- surrender ------------------------------------------------------
    @app.post("/api/surrender")
    def surrender(request: SurrenderRequest) -> dict[str, Any]:
        try:
            problem = get_problem(request.problem_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        meta = problem.merged_meta()
        payload: dict[str, Any] = {
            "problem_id": problem.id,
            "title": problem.title,
            "reference_code": read_source(problem, "reference"),
            "defense_qa": meta.get("defense_qa", []),
        }
        if request.mode.startswith("bug_hunt") or request.mode == "bughunt":
            payload["silent_bugs"] = meta.get("silent_bugs", [])
            payload["buggy_code"] = sanitize_buggy_source(
                read_source(problem, "buggy_1" if (request.variant or 1) == 1 else "buggy_2"),
                problem.id,
            )
        return payload

    # ---- stats / history ------------------------------------------------
    @app.get("/api/stats")
    def stats(limit: int = 20) -> dict[str, Any]:
        due = set(db.due_reviews())
        track_progress = []
        for track in load_tracks():
            total = len(track.problems)
            handcraft = sum(
                1 for p in track.problems if (db.mastery_row(p.id) or {}).get("handcraft_passed")
            )
            bughunt = sum(1 for p in track.problems if (db.mastery_row(p.id) or {}).get("bughunt_passed"))
            track_progress.append(
                {
                    "track": track.id,
                    "name": track.name,
                    "total": total,
                    "handcraft_passed": handcraft,
                    "bughunt_passed": bughunt,
                }
            )
        return {
            "stats": db.stats(),
            "environment": probe_environment().to_dict(),
            "tracks": track_progress,
            "recent_attempts": db.recent_attempts(limit=max(1, min(limit, 100))),
            "due_problems": sorted(due),
        }

    @app.get("/api/attempts")
    def attempts(limit: int = 30, problem_id: str | None = None) -> dict[str, Any]:
        return {"attempts": db.recent_attempts(limit=max(1, min(limit, 200)), problem_id=problem_id)}

    @app.get("/api/attempts/{attempt_id}")
    def attempt_detail(attempt_id: int) -> dict[str, Any]:
        detail = db.attempt_detail(attempt_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="attempt not found")
        return detail

    # ---- learning center -------------------------------------------------
    @app.get("/api/learn/catalog")
    def learn_catalog() -> dict[str, Any]:
        library = learn_module.get_library()
        payload = library.catalog_payload()
        progress = db.learn_progress_all()
        default_progress = {"learned": False, "favorite": False, "view_count": 0, "last_viewed_at": None}
        for item in payload["items"]:
            item["progress"] = progress.get(item["id"], dict(default_progress))
        payload["progress_summary"] = {
            "learned": sum(1 for row in progress.values() if row.get("learned")),
            "favorite": sum(1 for row in progress.values() if row.get("favorite")),
            "viewed": len(progress),
        }
        return payload

    @app.get("/api/learn/qa")
    def learn_qa(q: str = "", category: str = "all", limit: int = 200) -> dict[str, Any]:
        library = learn_module.get_library()
        return library.qa_payload(q, category, limit)

    @app.get("/api/learn/ask")
    def learn_ask(q: str = "", limit: int = 6) -> dict[str, Any]:
        library = learn_module.get_library()
        return library.ask(q, limit)

    @app.get("/api/learn/search")
    def learn_search(q: str = "", category: str = "all", limit: int = 50) -> dict[str, Any]:
        library = learn_module.get_library()
        return library.search_items(q, category, limit)

    @app.get("/api/learn/progress")
    def learn_progress() -> dict[str, Any]:
        return {"items": db.learn_progress_all()}

    @app.post("/api/learn/progress")
    def learn_progress_update(request: LearnProgressRequest) -> dict[str, Any]:
        library = learn_module.get_library()
        if library.get_item(request.item_id) is None:
            raise HTTPException(status_code=404, detail=f"未知学习条目: {request.item_id}")
        progress = db.set_learn_progress(request.item_id, learned=request.learned, favorite=request.favorite)
        return {"item_id": request.item_id, "progress": progress}

    @app.get("/api/learn/notes")
    def learn_notes(limit: int = 200) -> dict[str, Any]:
        return {"notes": db.list_qa_notes(limit=max(1, min(limit, 500)))}

    @app.post("/api/learn/notes")
    def learn_note_create(request: LearnNoteCreate) -> dict[str, Any]:
        try:
            note = db.add_qa_note(
                request.question,
                note=request.note,
                item_id=request.item_id,
                category=request.category,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"note": note}

    @app.patch("/api/learn/notes/{note_id}")
    def learn_note_update(note_id: int, request: LearnNoteUpdate) -> dict[str, Any]:
        try:
            note = db.update_qa_note(
                note_id,
                question=request.question,
                note=request.note,
                resolved=request.resolved,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if note is None:
            raise HTTPException(status_code=404, detail="问答笔记不存在")
        return {"note": note}

    @app.delete("/api/learn/notes/{note_id}")
    def learn_note_delete(note_id: int) -> dict[str, Any]:
        if not db.delete_qa_note(note_id):
            raise HTTPException(status_code=404, detail="问答笔记不存在")
        return {"ok": True, "id": note_id}

    @app.post("/api/learn/reload")
    def learn_reload() -> dict[str, Any]:
        library = learn_module.reload_library()
        return {"ok": True, "totals": library.stats()}

    @app.post("/api/learn/run")
    async def learn_run(request: LearnRunRequest) -> dict[str, Any]:
        mode = (request.mode or "candidate").strip().lower()
        if mode not in ("reference", "candidate"):
            raise HTTPException(status_code=422, detail="mode 只能是 reference 或 candidate")
        if mode == "candidate" and not (request.code or "").strip():
            raise HTTPException(status_code=422, detail="candidate 模式需要提供 code")
        try:
            from .leet_runner import run_hot100  # imported lazily: optional module
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=503, detail=f"Hot 100 运行器尚未就绪: {exc}") from exc
        timeout_sec = 10.0
        if request.timeout_sec is not None:
            timeout_sec = max(1.0, min(float(request.timeout_sec), 15.0))
        code = request.code if mode == "candidate" else None
        try:
            result = await run_in_threadpool(run_hot100, request.problem_id, code, mode, timeout_sec)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"运行失败: {type(exc).__name__}: {exc}") from exc
        return result

    @app.get("/api/learn/item/{item_id}")
    def learn_item(item_id: str, record: bool = True) -> dict[str, Any]:
        library = learn_module.get_library()
        detail = library.get_item(item_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"未知学习条目: {item_id}")
        if record:
            progress = db.record_learn_view(item_id)
        else:
            progress = db.learn_progress_all().get(
                item_id, {"learned": False, "favorite": False, "view_count": 0, "last_viewed_at": None}
            )
        detail["progress"] = progress
        return detail

    # ---- mock interview -------------------------------------------------
    @app.get("/api/mock")
    def mock_paper() -> dict[str, Any]:
        env = probe_environment().to_dict()
        selected = _select_mock_problems(env)
        items = []
        for problem in selected:
            code, _variant = code_for_mode(problem, "handcraft", None)
            items.append(
                {
                    "problem": _public_meta(problem),
                    "code": code,
                    "filename": f"{problem.dir_name}.py",
                    "timer_sec": MOCK_DURATION_SEC,
                    "role": "Track 0 工程数据结构" if problem.track == "T0" else f"{problem.track} 核心算子",
                }
            )
        return {
            "paper_id": uuid.uuid4().hex[:10],
            "duration_sec": MOCK_DURATION_SEC,
            "rules": [
                "45 分钟内完成两道题，期间锁定参考答案与防伪追问",
                "Ctrl/Cmd + Enter 可随时提交单题核验（不消耗套卷时间）",
                "交卷后生成核验报告：耗时、失败次数、Shape 报错次数",
            ],
            "problems": items,
        }

    # ---- static frontend ------------------------------------------------
    @app.get("/learn")
    def learn_page() -> FileResponse:
        learn_path = WEB_DIR / "learn.html"
        if not learn_path.is_file():
            raise HTTPException(status_code=503, detail="web/learn.html 尚未构建")
        return FileResponse(learn_path)

    @app.get("/")
    def index() -> FileResponse:
        index_path = WEB_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=503, detail="web/index.html 尚未构建")
        return FileResponse(index_path)

    @app.exception_handler(404)
    async def _not_found(_request, exc):  # noqa: ANN001
        return JSONResponse(status_code=404, content={"detail": getattr(exc, "detail", "not found")})

    if ASSETS_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(ASSETS_DIR)), name="static")
    if VENDOR_DIR.is_dir():
        app.mount("/vendor", StaticFiles(directory=str(VENDOR_DIR)), name="vendor")
    return app


app = create_app()


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    parser = argparse.ArgumentParser(description="handcraft-llm-kernels web whiteboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--reload", action="store_true")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)
    os.environ["HCLK_PORT"] = str(args.port)
    print(f"[hclk] serving on http://localhost:{args.port}  (Ctrl+C to stop)")
    uvicorn.run("engine.server:app", host=args.host, port=args.port, reload=args.reload, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
