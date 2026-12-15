"""Curriculum registry: parses ``curriculum_manifest.yaml`` and every
``problems/<id>_<slug>/meta.yaml`` into typed records shared by the CLI, the
FastAPI server and the self-check tooling.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "curriculum_manifest.yaml"
PROBLEMS_DIR = REPO_ROOT / "problems"
WORKSPACE_DIR = REPO_ROOT / "workspace"
DATA_DIR = REPO_ROOT / "data"
TMP_DIR = REPO_ROOT / ".tmp"

T0_ID = "T0"

REQUIRED_META_KEYS = (
    "id",
    "track",
    "slug",
    "title",
    "difficulty",
    "time_limit_min",
    "requires_grad",
    "requires_cuda",
    "banned_calls",
    "signature",
    "core_formula",
    "io_contract",
    "roofline",
    "edge_cases",
    "silent_bugs",
    "defense_qa",
)


@dataclass
class Problem:
    """One curriculum problem, merged from the manifest and meta.yaml."""

    id: str
    track: str
    slug: str
    title: str
    difficulty: str
    time_limit_min: int
    requires_grad: bool
    requires_cuda: bool
    banned_calls: list[str]
    signature: str
    edge_cases: list[str]
    silent_bugs: list[str]
    defense_questions: list[str]
    raw: dict[str, Any] = field(default_factory=dict)

    # ---- paths -----------------------------------------------------------
    @property
    def dir_name(self) -> str:
        return f"{self.id}_{self.slug}"

    @property
    def problem_dir(self) -> Path:
        return PROBLEMS_DIR / self.dir_name

    @property
    def meta_path(self) -> Path:
        return self.problem_dir / "meta.yaml"

    @property
    def starter_path(self) -> Path:
        return self.problem_dir / "starter.py"

    @property
    def reference_path(self) -> Path:
        return self.problem_dir / "reference.py"

    @property
    def buggy_paths(self) -> tuple[Path, Path]:
        return self.problem_dir / "buggy_1.py", self.problem_dir / "buggy_2.py"

    @property
    def test_suite_path(self) -> Path:
        return self.problem_dir / "test_suite.py"

    # ---- cohort helpers --------------------------------------------------
    @property
    def timeout_sec(self) -> int:
        """Compute budget handed to the sandboxed child (CPU vs Triton)."""
        if self.requires_cuda:
            return 40
        return 15

    @property
    def mode_timer_min(self) -> dict[str, int]:
        """Interactive countdowns for the three training modes."""
        base = max(int(self.time_limit_min), 10)
        return {
            "handcraft": base,
            "bughunt": 15,
            "mock": 45,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "track": self.track,
            "slug": self.slug,
            "title": self.title,
            "difficulty": self.difficulty,
            "time_limit_min": self.time_limit_min,
            "requires_grad": self.requires_grad,
            "requires_cuda": self.requires_cuda,
            "banned_calls": list(self.banned_calls),
            "signature": self.signature,
            "edge_cases": list(self.edge_cases),
            "silent_bugs": list(self.silent_bugs),
            "defense_questions": list(self.defense_questions),
            "dir_name": self.dir_name,
        }

    def merged_meta(self) -> dict[str, Any]:
        """manifest fields + meta.yaml overrides (meta.yaml wins)."""
        meta: dict[str, Any] = dict(self.raw)
        if self.meta_path.exists():
            with self.meta_path.open("r", encoding="utf-8") as fh:
                loaded = yaml.safe_load(fh) or {}
            if not isinstance(loaded, dict):
                raise ValueError(f"{self.meta_path} must contain a YAML mapping")
            meta.update(loaded)
        return meta


@dataclass
class Track:
    id: str
    name: str
    problems: list[Problem] = field(default_factory=list)
    requires_cuda: bool = False


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _parse_problem(raw: dict[str, Any]) -> Problem:
    missing = [k for k in ("id", "track", "slug", "title") if not raw.get(k)]
    if missing:
        raise ValueError(f"manifest problem is missing required keys: {missing}")
    return Problem(
        id=str(raw["id"]),
        track=str(raw["track"]),
        slug=str(raw["slug"]),
        title=str(raw["title"]),
        difficulty=str(raw.get("difficulty", "Medium")),
        time_limit_min=int(raw.get("time_limit_min", 20)),
        requires_grad=bool(raw.get("requires_grad", False)),
        requires_cuda=bool(raw.get("requires_cuda", False)),
        banned_calls=_as_list(raw.get("banned_calls")),
        signature=str(raw.get("signature", "")),
        edge_cases=_as_list(raw.get("edge_cases")),
        silent_bugs=_as_list(raw.get("silent_bugs")),
        defense_questions=_as_list(raw.get("defense_questions")),
        raw=dict(raw),
    )


@functools.lru_cache(maxsize=1)
def load_manifest(manifest_path: str | None = None) -> dict[str, Any]:
    path = Path(manifest_path) if manifest_path else MANIFEST_PATH
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


@functools.lru_cache(maxsize=1)
def load_problems() -> list[Problem]:
    data = load_manifest()
    problems = [_parse_problem(raw) for raw in data.get("problems", [])]
    ids = [p.id for p in problems]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate problem ids in manifest: {sorted(dupes)}")
    return problems


@functools.lru_cache(maxsize=1)
def load_tracks() -> list[Track]:
    data = load_manifest()
    raw_tracks = data.get("tracks", [])
    problem_map: dict[str, list[Problem]] = {}
    for problem in load_problems():
        problem_map.setdefault(problem.track, []).append(problem)
    tracks: list[Track] = []
    for raw in raw_tracks:
        track_id = str(raw["id"])
        track_problems = problem_map.get(track_id, [])
        tracks.append(
            Track(
                id=track_id,
                name=str(raw.get("name", track_id)),
                problems=track_problems,
                requires_cuda=bool(track_problems) and all(p.requires_cuda for p in track_problems),
            )
        )
    # Any problem whose track is not declared still shows up (defensive).
    declared = {t.id for t in tracks}
    for track_id, track_problems in problem_map.items():
        if track_id not in declared:
            tracks.append(Track(id=track_id, name=track_id, problems=track_problems))
    return tracks


@functools.lru_cache(maxsize=1)
def problem_map() -> dict[str, Problem]:
    return {p.id: p for p in load_problems()}


def get_problem(problem_id: str) -> Problem:
    try:
        return problem_map()[problem_id]
    except KeyError as exc:
        known = ", ".join(sorted(problem_map()))
        raise KeyError(f"unknown problem id {problem_id!r}. Known: {known}") from exc


def track_of(problem_id: str) -> Track:
    problem = get_problem(problem_id)
    for track in load_tracks():
        if track.id == problem.track:
            return track
    raise KeyError(f"track {problem.track!r} not declared in manifest")


def validate_assets() -> list[str]:
    """Structural validation of the generated problem assets.

    Returns a list of human readable issues; an empty list means the whole
    curriculum directory tree is structurally complete.
    """
    issues: list[str] = []
    for problem in load_problems():
        pdir = problem.problem_dir
        if not pdir.is_dir():
            issues.append(f"{problem.id}: missing problem directory {pdir.name}")
            continue
        for path in (
            problem.meta_path,
            problem.starter_path,
            problem.reference_path,
            problem.test_suite_path,
            *problem.buggy_paths,
        ):
            if not path.is_file():
                issues.append(f"{problem.id}: missing {path.name}")
            elif path.stat().st_size < 40:
                issues.append(f"{problem.id}: suspiciously small {path.name}")
        if problem.meta_path.is_file():
            try:
                meta = problem.merged_meta()
            except Exception as exc:  # noqa: BLE001 - surfaced to the operator
                issues.append(f"{problem.id}: meta.yaml parse error: {exc}")
                continue
            for key in REQUIRED_META_KEYS:
                if key not in meta:
                    issues.append(f"{problem.id}: meta.yaml missing key {key!r}")
            bugs = meta.get("silent_bugs") or []
            if not isinstance(bugs, list) or len(bugs) < 2:
                issues.append(f"{problem.id}: meta.yaml needs 2 silent_bugs entries")
            defense = meta.get("defense_qa") or []
            if not isinstance(defense, list) or len(defense) < 1:
                issues.append(f"{problem.id}: meta.yaml needs defense_qa entries")
    return issues
