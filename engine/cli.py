"""Command line interface: ``hclk list | start | judge | mock | stats | verify | surrender``.

The CLI is the "local IDE" end of the dual-interface design:
* ``hclk start T1-03 --mode handcraft`` drops the blank template into
  ``workspace/current/T1-03_causal_gqa_attention.py``;
* ``hclk judge T1-03`` runs the same four-gate judge used by the web whiteboard
  and persists the attempt into SQLite.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

from .curriculum import REPO_ROOT, WORKSPACE_DIR, get_problem, load_problems, load_tracks
from .db import QUALITY_LABELS, get_db
from .envprobe import probe_environment
from .judge_runner import JudgeOptions, code_for_mode, judge_code, read_source
from . import VERDICT_LABELS

WORKSPACE_CURRENT = WORKSPACE_DIR / "current"
WORKSPACE_MOCK = WORKSPACE_DIR / "mock"

VERDICT_STYLE = {
    "PASSED": "bold green",
    "SKIPPED_CUDA": "bold yellow",
    "FORBIDDEN_API": "bold red",
    "SHAPE_ERROR": "bold red",
    "NUMERICAL_FAIL": "bold red",
    "GRAD_FAIL": "bold red",
    "RUNTIME_ERROR": "bold red",
    "TIMEOUT": "bold red",
    "ASSET_ERROR": "bold magenta",
}
GATE_STYLE = {"PASS": "green", "FAIL": "red", "SKIPPED": "yellow", "PENDING": "dim"}


def _console():
    from rich.console import Console

    try:
        width = max(110, shutil.get_terminal_size().columns)
    except Exception:  # noqa: BLE001
        width = 120
    return Console(highlight=False, soft_wrap=False, width=width)


def _one_line(text: str | None, limit: int = 320) -> str:
    """Collapse a (possibly giant traceback) diagnostic into one readable line."""
    if not text:
        return ""
    raw = str(text)
    if "Traceback (most recent call last)" in raw:
        head = raw.split("Traceback", 1)[0].strip()
        tail = raw.strip().splitlines()[-1] if raw.strip() else ""
        raw = head if tail and tail in head else f"{head} {tail}".strip()
    raw = raw.replace("[candidate] ", "").replace("[reference] ", "")
    return " ".join(raw.split())[:limit]


def _ensure_utf8() -> None:
    from .console import ensure_console

    ensure_console()


def _print_environment(console) -> None:
    env = probe_environment()
    console.print(f"[dim]Python[/] {env.python_executable}")
    console.print(f"[dim]PyTorch[/] {env.torch_version or '[red]缺失[/]'}   [dim]环境[/] {env.gpu_label}")
    if env.torch_error:
        console.print(f"[red]torch 探测失败:[/] {env.torch_error}")
    if not env.cuda_available:
        console.print("[yellow]Track 4 (Triton) 将标记为 [需要 CUDA 环境] 并优雅跳过。[/]")


def _format_seconds(seconds: int | None) -> str:
    if not seconds:
        return "-"
    minutes, sec = divmod(int(seconds), 60)
    return f"{minutes}m{sec:02d}s" if minutes else f"{sec}s"


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------
def cmd_list(args: argparse.Namespace) -> int:
    from rich.table import Table

    console = _console()
    db = get_db()
    due = set(db.due_reviews())
    tracks = load_tracks()
    wanted = {token.strip().upper() for token in (args.track or "").split(",") if token.strip()}
    if wanted:
        tracks = [track for track in tracks if track.id in wanted]
    console.rule("[bold cyan]handcraft-llm-kernels · 题库导航")
    _print_environment(console)
    for track in tracks:
        table = Table(
            title=f"[bold]{track.id} · {track.name}[/]"
            + ("  [yellow](需要 CUDA)[/]" if track.requires_cuda else ""),
            show_lines=False,
            header_style="bold blue",
            expand=True,
        )
        table.add_column("ID", no_wrap=True)
        table.add_column("难度", no_wrap=True)
        table.add_column("题目标题", overflow="fold")
        table.add_column("白板", justify="center", no_wrap=True)
        table.add_column("排错", justify="center", no_wrap=True)
        table.add_column("待复习", justify="center", no_wrap=True)
        for problem in track.problems:
            row = db.mastery_row(problem.id) or {}
            table.add_row(
                problem.id,
                problem.difficulty,
                problem.title,
                "[green]✅[/]" if row.get("handcraft_passed") else "[dim]·[/]",
                "[green]✅[/]" if row.get("bughunt_passed") else "[dim]·[/]",
                "[magenta]🔁[/]" if problem.id in due else "[dim]·[/]",
            )
        console.print(table)
    console.print("[dim]用法: hclk start <ID> --mode handcraft|bughunt   |   hclk judge <ID>[/]")
    return 0


# ---------------------------------------------------------------------------
# start
# ---------------------------------------------------------------------------
def cmd_start(args: argparse.Namespace) -> int:
    console = _console()
    problem = get_problem(args.problem_id)
    mode = args.mode
    variant = args.variant or (1 if mode in ("bughunt", "bug_hunt") else None)
    code, variant_norm = code_for_mode(problem, mode, variant)
    WORKSPACE_CURRENT.mkdir(parents=True, exist_ok=True)
    target = WORKSPACE_CURRENT / f"{problem.dir_name}.py"
    if target.exists() and not args.force:
        console.print(f"[yellow]已存在未提交的作答文件，未覆盖：[/]{target}")
        console.print("[dim]如需重置请加 --force[/]")
        return 0
    target.write_text(code, encoding="utf-8")
    timer = problem.mode_timer_min.get("bughunt" if variant else "handcraft", problem.time_limit_min)
    console.rule(f"[bold cyan]{problem.id} · {problem.title}")
    console.print(f"[bold]Track[/]   {problem.track}   [bold]难度[/] {problem.difficulty}   [bold]限时[/] {timer} 分钟")
    console.print(f"[bold]模式[/]    " + ("硅谷静默 Bug 排错 (buggy_%d.py)" % (variant_norm or 1) if variant else "白板手撕 (starter.py)"))
    console.print(f"[bold]签名[/]    {problem.signature}")
    if problem.banned_calls:
        console.print("[bold red]禁用 API[/] " + ", ".join(problem.banned_calls))
    console.print(f"\n[green]作答文件 →[/] {target}")
    console.print("[dim]编辑完成后运行: hclk judge %s%s[/]" % (problem.id, "" if not variant else f" --variant {variant_norm}"))
    return 0


# ---------------------------------------------------------------------------
# judge
# ---------------------------------------------------------------------------
def _print_judge_result(console, result: dict, problem_id: str) -> None:
    from rich.panel import Panel
    from rich.table import Table

    verdict = str(result.get("verdict"))
    style = VERDICT_STYLE.get(verdict, "white")
    console.print()
    console.print(
        Panel(
            f"[{style}]VERDICT: {verdict}[/]  ·  {result.get('verdict_label', '')}\n"
            f"[dim]耗时 {result.get('duration_sec', 0)}s · max_abs_diff={result.get('max_abs_diff')} "
            f"· grad_max_abs_diff={result.get('grad_max_abs_diff')}[/]\n"
            + (f"[red]{_one_line(result.get('error_summary'), 500)}[/]" if result.get("error_summary") else ""),
            title=f"[bold]{problem_id} 四重门禁核验结果",
            border_style="green" if verdict == "PASSED" else "red",
        )
    )
    table = Table(show_header=True, header_style="bold blue", expand=True)
    table.add_column("门禁", no_wrap=True)
    table.add_column("状态", no_wrap=True)
    table.add_column("诊断", overflow="fold")
    for key in ("gate1", "gate2", "gate3", "gate4"):
        gate = (result.get("gates") or {}).get(key) or {}
        status = str(gate.get("status", "-"))
        table.add_row(
            str(gate.get("title", key)),
            f"[{GATE_STYLE.get(status, 'white')}]{status}[/]",
            _one_line(gate.get("detail"), 320),
        )
    console.print(table)
    case_results = result.get("case_results") or []
    if case_results:
        case_table = Table(title="用例矩阵", show_header=True, header_style="bold blue", expand=True)
        case_table.add_column("用例", no_wrap=True)
        case_table.add_column("kind", no_wrap=True)
        case_table.add_column("结果", no_wrap=True)
        case_table.add_column("max_abs_diff", justify="right")
        case_table.add_column("detail", overflow="fold")
        for case in case_results:
            case_table.add_row(
                str(case.get("case")),
                str(case.get("kind")),
                "[green]ok[/]" if case.get("ok") else f"[red]{case.get('stage')}[/]",
                f"{case.get('max_abs_diff'):.3g}" if case.get("max_abs_diff") is not None else "-",
                "-" if case.get("ok") else _one_line(case.get("detail"), 220),
            )
        console.print(case_table)
    if verdict == "PASSED":
        console.print("[bold green]🎉 全部门禁通过！前往 Web 端可以查看面试官防伪追问卡并打卡熟练度。[/]")
    elif verdict == "SKIPPED_CUDA":
        console.print("[yellow]当前机器无 CUDA，Track 4 按规范跳过（不计失败）。[/]")
    elif "NotImplementedError" in str(result.get("error_summary") or ""):
        console.print("[yellow]作答文件仍是空白模板：请先实现 starter 中的函数/类，再提交核验。[/]")
    else:
        console.print("[yellow]提示: hclk surrender %s 可放弃并查看参考实现。[/]" % problem_id)


def cmd_judge(args: argparse.Namespace) -> int:
    console = _console()
    problem = get_problem(args.problem_id)
    if args.file:
        source = Path(args.file)
    else:
        source = WORKSPACE_CURRENT / f"{problem.dir_name}.py"
    if not source.is_file():
        console.print(f"[red]找不到作答文件:[/] {source}")
        console.print(f"[dim]先运行: hclk start {problem.id} --mode {args.mode}[/]")
        return 2
    code = source.read_text(encoding="utf-8")
    mode = args.mode
    if mode in ("bughunt", "bug_hunt"):
        mode = f"bug_hunt_{args.variant or 1}"
    started = time.perf_counter()
    result = judge_code(
        problem.id,
        code,
        mode=mode,
        variant=args.variant if mode.startswith("bug_hunt") else None,
        options=JudgeOptions(benchmark=not args.no_bench),
    )
    duration = int(max(1, round(time.perf_counter() - started)))
    get_db().record_attempt(
        problem_id=problem.id,
        mode=mode,
        verdict=str(result.get("verdict")),
        duration_sec=duration,
        submitted_code=code,
        max_abs_diff=result.get("max_abs_diff"),
        error_summary=result.get("error_summary"),
    )
    result["duration_sec"] = duration
    result["verdict_label"] = VERDICT_LABELS.get(str(result.get("verdict")), str(result.get("verdict")))
    _print_judge_result(console, result, problem.id)
    return 0 if result.get("verdict") in ("PASSED", "SKIPPED_CUDA") else 1


# ---------------------------------------------------------------------------
# mock
# ---------------------------------------------------------------------------
def cmd_mock(args: argparse.Namespace) -> int:
    import random

    console = _console()
    env = probe_environment()
    problems = load_problems()
    t0 = [p for p in problems if p.track == "T0"]
    pool = [p for p in problems if p.track in ("T1", "T2", "T3")]
    if env.cuda_available:
        pool += [p for p in problems if p.track == "T4"]
    first = random.choice(t0) if t0 else random.choice(problems)
    second = random.choice(pool) if pool else random.choice(problems)
    paper = [first, second]
    WORKSPACE_MOCK.mkdir(parents=True, exist_ok=True)
    console.rule("[bold red]45 分钟大厂模拟核验套卷")
    console.print("[bold]规则[/] 期间锁定参考答案与防伪追问；Ctrl+C 可中止；交卷后生成核验报告。")
    for index, problem in enumerate(paper, start=1):
        code, _ = code_for_mode(problem, "handcraft")
        target = WORKSPACE_MOCK / f"{problem.dir_name}.py"
        target.write_text(code, encoding="utf-8")
        console.print(
            f"\n[bold cyan]第 {index} 题[/] {problem.id} · {problem.title}  "
            f"[dim]({problem.track}, {problem.difficulty}, 建议 {problem.time_limit_min} 分钟)[/]\n"
            f"  [green]作答文件 →[/] {target}\n"
            f"  [dim]交卷判题: hclk judge {problem.id} --mode mock --file {target}[/]"
        )
    console.print("\n[bold]限时 45:00 开始计时，祝好运！[/]")
    return 0


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------
def cmd_stats(args: argparse.Namespace) -> int:
    from rich.table import Table

    console = _console()
    db = get_db()
    stats = db.stats()
    console.rule("[bold cyan]刷题统计")
    _print_environment(console)
    table = Table(show_header=False, box=None)
    table.add_column("指标", style="bold")
    table.add_column("值")
    table.add_row("总提交次数", str(stats["total_attempts"]))
    table.add_row("通过次数", str(stats["total_passed"]))
    table.add_row("通过率", f"{stats['pass_rate']}%")
    table.add_row("白板通关", f"{stats['solved_handcraft']} / {len(load_problems())}")
    table.add_row("排错通关", f"{stats['solved_bughunt']} / {len(load_problems())}")
    table.add_row("今日待复习", str(stats["due_reviews"]))
    table.add_row("平均通关耗时", _format_seconds(stats.get("avg_pass_duration_sec")))
    console.print(table)

    track_table = Table(title="Track 进度", header_style="bold blue")
    track_table.add_column("Track")
    track_table.add_column("名称")
    track_table.add_column("白板", justify="center")
    track_table.add_column("排错", justify="center")
    for track in load_tracks():
        handcraft = sum(1 for p in track.problems if (db.mastery_row(p.id) or {}).get("handcraft_passed"))
        bughunt = sum(1 for p in track.problems if (db.mastery_row(p.id) or {}).get("bughunt_passed"))
        track_table.add_row(
            track.id, track.name, f"{handcraft}/{len(track.problems)}", f"{bughunt}/{len(track.problems)}"
        )
    console.print(track_table)

    due = db.due_reviews()
    if due:
        console.print("[magenta]待复习题目:[/] " + ", ".join(due[:20]))

    attempts = db.recent_attempts(limit=10)
    if attempts:
        recent = Table(title="最近提交", header_style="bold blue")
        recent.add_column("时间")
        recent.add_column("题目")
        recent.add_column("模式")
        recent.add_column("结果")
        recent.add_column("耗时", justify="right")
        for row in attempts:
            recent.add_row(
                str(row["created_at"]),
                row["problem_id"],
                row["mode"],
                f"[{VERDICT_STYLE.get(row['verdict'], 'white')}]{row['verdict']}[/]",
                _format_seconds(row["duration_sec"]),
            )
        console.print(recent)
    return 0


# ---------------------------------------------------------------------------
# surrender / verify / serve
# ---------------------------------------------------------------------------
def cmd_learn(args: argparse.Namespace) -> int:
    """学习中心 CLI：list / show / qa / ask / notes。"""
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.syntax import Syntax
    from rich.table import Table

    from .learn import CATEGORY_SHORT, get_library

    console = _console()
    library = get_library()
    action = (args.action or "list").lower()

    if action == "list":
        result = library.search_items(args.search or "", args.category or "all", limit=args.limit)
        console.rule("[bold cyan]学习中心 · 题库")
        console.print(
            f"[dim]共 {result['total']} 条 · 分类={args.category or 'all'} · 用 `hclk learn show <ID>` 查看题解/讲义[/]"
        )
        table = Table(show_header=True, header_style="bold blue", expand=True)
        table.add_column("ID", no_wrap=True)
        table.add_column("分类", no_wrap=True)
        table.add_column("标题", overflow="fold")
        table.add_column("难度", no_wrap=True)
        table.add_column("已学", justify="center")
        table.add_column("收藏", justify="center")
        progress = get_db().learn_progress_all()
        for item in result["items"]:
            state = progress.get(item["id"], {})
            table.add_row(
                item["id"],
                CATEGORY_SHORT.get(item["category"], item["category"]),
                item["title"],
                item.get("difficulty") or "-",
                "[green]✓[/]" if state.get("learned") else "[dim]·[/]",
                "[yellow]★[/]" if state.get("favorite") else "[dim]·[/]",
            )
        console.print(table)
        return 0

    if action == "show":
        item_id = args.value or args.search or ""
        if not item_id:
            console.print("[red]用法: hclk learn show <ITEM_ID>[/]")
            return 2
        detail = library.get_item(item_id)
        if detail is None:
            console.print(f"[red]未知学习条目: {item_id}[/]")
            return 2
        title = f"[bold cyan]{detail['id']} · {detail['title']}[/]"
        source = detail.get("source") or {}
        meta_line = f"[dim]{CATEGORY_SHORT.get(detail['category'], detail['category'])} · {detail.get('difficulty') or ''} · 来源 {source.get('repo', '-')} / {source.get('license', '-')}[/]"
        console.print(Panel(title + "\n" + meta_line, border_style="blue"))
        category = detail["category"]
        if category == "kernel":
            console.print(Markdown(detail.get("lecture_md") or "_讲义尚未生成_"))
            console.rule("[bold]参考实现")
            console.print(Syntax(detail.get("reference_code", ""), "python", theme="monokai", line_numbers=True))
        elif category == "hot100":
            console.rule("[bold]题目")
            console.print(Markdown(detail.get("statement_md", "")))
            console.rule("[bold]题解精讲")
            console.print(Markdown(detail.get("explanation_md", "")))
            console.rule("[bold]参考代码（Python）")
            console.print(Syntax(detail.get("solution_py", ""), "python", theme="monokai", line_numbers=True))
        elif category == "vlm":
            console.rule("[bold]答题要点")
            for point in detail.get("key_points", []):
                console.print(f"  • {point}")
            console.rule("[bold]参考答案")
            console.print(Markdown(detail.get("answer_md", "")))
            for follow in detail.get("follow_ups", []):
                console.print(Panel(Markdown(follow.get("answer", "")), title=f"[bold]追问：{follow.get('question', '')}"))
        else:
            console.print(Markdown(detail.get("content_md", "")))
        return 0

    if action == "qa":
        result = library.qa_payload(args.search or "", args.category or "all", limit=args.limit)
        console.rule(f"[bold cyan]答疑中心 · {result['total']} 条")
        for entry in result["items"]:
            console.print(Panel(Markdown(entry["answer"]), title=f"[bold cyan]{entry['question']}", border_style="blue"))
        if not result["items"]:
            console.print("[yellow]没有匹配的答疑条目[/]")
        return 0

    if action == "ask":
        query = args.value or args.search or ""
        if not query:
            console.print("[red]用法: hclk learn ask \"GQA 的 KV Cache 怎么算\"[/]")
            return 2
        result = library.ask(query, limit=args.limit)
        console.rule(f"[bold cyan]知识库检索 · {query}")
        for index, hit in enumerate(result["results"], start=1):
            console.print(
                Panel(
                    f"{hit['snippet']}\n\n[dim]来源：{hit['item_title']} · {hit['heading']} → /learn?item={hit['item_id']}[/]",
                    title=f"[bold]{index}. {hit['item_title']}[/]",
                    border_style="green",
                )
            )
        if not result["results"]:
            console.print("[yellow]本地知识库没有找到相关内容；可以试试更具体的关键词，或在 Web 学习中心「我的笔记」里记录问题。[/]")
        return 0

    if action == "notes":
        notes = get_db().list_qa_notes(limit=args.limit)
        console.rule("[bold cyan]我的提问 / 笔记")
        table = Table(show_header=True, header_style="bold blue", expand=True)
        table.add_column("ID", no_wrap=True)
        table.add_column("状态", no_wrap=True)
        table.add_column("关联", no_wrap=True)
        table.add_column("问题", overflow="fold")
        table.add_column("笔记", overflow="fold")
        for note in notes:
            table.add_row(
                str(note["id"]),
                "[green]已解决[/]" if note["resolved"] else "[yellow]待解决[/]",
                note.get("item_id") or "-",
                note["question"],
                (note.get("note") or "")[:80],
            )
        console.print(table)
        if not notes:
            console.print("[dim]还没有笔记；在 Web 学习中心「答疑中心 → 我的笔记」里添加。[/]")
        return 0

    console.print(f"[red]未知 learn 动作: {action}[/]")
    return 2


def cmd_surrender(args: argparse.Namespace) -> int:
    from rich.panel import Panel
    from rich.syntax import Syntax

    console = _console()
    problem = get_problem(args.problem_id)
    meta = problem.merged_meta()
    console.print(
        Panel(
            "[red]已放弃本题[/] —— 参考实现与防伪追问已解锁。建议先口述思路，再看代码。",
            border_style="red",
        )
    )
    console.print(Syntax(read_source(problem, "reference"), "python", theme="monokai", line_numbers=True))
    for item in meta.get("defense_qa", []):
        console.print(Panel(str(item.get("answer", "")), title=f"[bold cyan]追问: {item.get('question', '')}"))
    if args.mode.startswith("bug_hunt"):
        for bug in meta.get("silent_bugs", []):
            console.print(Panel(str(bug.get("root_cause", "")), title=f"[bold red]Bug {bug.get('variant')} 根因"))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import verify_problem  # noqa: PLC0415

    return verify_problem.main([args.problem_id] + ([] if not args.no_bench else ["--no-bench"]))


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import main as server_main  # noqa: PLC0415

    return server_main(["--host", args.host, "--port", str(args.port), "--log-level", args.log_level])


def cmd_selfcheck(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import selfcheck  # noqa: PLC0415

    argv = ["--jobs", str(args.jobs)]
    if args.no_bench:
        argv.append("--no-bench")
    return selfcheck.main(argv)


# ---------------------------------------------------------------------------
# argument parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hclk",
        description="handcraft-llm-kernels · 本地无 AI 手撕算子与核验系统",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="列出题库 / 通关状态 / 待复习")
    p_list.add_argument("--track", default="", help="只看指定 Track，如 T0,T1")
    p_list.set_defaults(func=cmd_list)

    p_start = sub.add_parser("start", help="把题目模板拉取到 workspace/current/")
    p_start.add_argument("problem_id")
    p_start.add_argument("--mode", default="handcraft", choices=["handcraft", "bughunt", "bug_hunt"])
    p_start.add_argument("--variant", type=int, choices=[1, 2], default=None)
    p_start.add_argument("--force", action="store_true", help="覆盖已有作答文件")
    p_start.set_defaults(func=cmd_start)

    p_judge = sub.add_parser("judge", help="用四重门禁核验 workspace 中的作答")
    p_judge.add_argument("problem_id")
    p_judge.add_argument("--mode", default="handcraft")
    p_judge.add_argument("--variant", type=int, choices=[1, 2], default=None)
    p_judge.add_argument("--file", default=None, help="指定作答文件（默认 workspace/current/<id>_<slug>.py）")
    p_judge.add_argument("--no-bench", action="store_true", help="跳过 Gate 4 benchmark")
    p_judge.set_defaults(func=cmd_judge)

    p_mock = sub.add_parser("mock", help="生成 45 分钟模拟套卷")
    p_mock.set_defaults(func=cmd_mock)

    p_learn = sub.add_parser("learn", help="学习中心：题库 / 题解讲义 / 答疑检索 / 我的笔记")
    p_learn.add_argument("action", nargs="?", default="list", choices=["list", "show", "qa", "ask", "notes"])
    p_learn.add_argument("value", nargs="?", default="", help="show 的 item id / ask 的问题")
    p_learn.add_argument("--category", default="all", help="kernel | hot100 | vlm | tutorials | all（qa 还支持 general）")
    p_learn.add_argument("--search", default="", help="按关键词过滤/搜索")
    p_learn.add_argument("--limit", type=int, default=20)
    p_learn.set_defaults(func=cmd_learn)

    p_stats = sub.add_parser("stats", help="查看刷题统计 / 复习计划")
    p_stats.set_defaults(func=cmd_stats)

    p_surrender = sub.add_parser("surrender", help="放弃本题并查看参考实现与防伪追问")
    p_surrender.add_argument("problem_id")
    p_surrender.add_argument("--mode", default="handcraft")
    p_surrender.add_argument("--variant", type=int, choices=[1, 2], default=1)
    p_surrender.set_defaults(func=cmd_surrender)

    p_verify = sub.add_parser("verify", help="用真实判题引擎自检单题资产（reference/buggy）")
    p_verify.add_argument("problem_id")
    p_verify.add_argument("--no-bench", action="store_true")
    p_verify.set_defaults(func=cmd_verify)

    p_self = sub.add_parser("selfcheck", help="全题库阶段 2 自检（72 次真实判题）")
    p_self.add_argument("--jobs", type=int, default=4)
    p_self.add_argument("--no-bench", action="store_true")
    p_self.set_defaults(func=cmd_selfcheck)

    p_serve = sub.add_parser("serve", help="启动 Web 刷题台 (localhost:8765)")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--log-level", default="warning")
    p_serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyError as exc:
        _console().print(f"[red]{exc}[/]")
        return 2
    except KeyboardInterrupt:
        _console().print("[yellow]已中止[/]")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
