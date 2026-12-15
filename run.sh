#!/usr/bin/env bash
# =============================================================================
#  handcraft-llm-kernels · 一键启动脚本
#
#  1. 环境探测     : 找到可用的 Python / 虚拟环境 / PyTorch / CUDA
#  2. 题库自检     : 手撕 24 题（reference ×24 + buggy ×48）+ 学习中心题库完整性
#  3. 启动刷题台   : 本地 http://localhost:8765 （Web 白板 + 学习中心 /learn + API）
#
#  用法:
#    ./run.sh                     # 完整流程（环境 → 自检 → 启动）
#    ./run.sh --quick             # 跳过 24 题自检，直接启动（资产/学习中心校验仍会执行）
#    ./run.sh --port 9000         # 指定端口
#    ./run.sh --no-browser        # 不自动打开浏览器
#    ./run.sh --jobs 8            # 自检并行度
#    ./run.sh --full-bench        # 自检时同时跑 Gate 4 Benchmark
#    ./run.sh --force             # 即使自检失败也启动
# =============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

# 统一 UTF-8 输出，避免 Windows GBK 控制台在打印 ✅/中文时抛 UnicodeEncodeError
export PYTHONIOENCODING="utf-8"
export PYTHONUTF8="1"

HOST="127.0.0.1"
PORT="8765"
JOBS="4"
OPEN_BROWSER=1
RUN_SELFCHECK=1
BENCH_FLAG="--no-bench"
FORCE=0

C_RESET="\033[0m"; C_RED="\033[31m"; C_GREEN="\033[32m"; C_YELLOW="\033[33m"; C_CYAN="\033[36m"; C_DIM="\033[2m"
say()  { printf "${C_CYAN}[hclk]${C_RESET} %s\n" "$*"; }
ok()   { printf "${C_GREEN}[ OK ]${C_RESET} %s\n" "$*"; }
warn() { printf "${C_YELLOW}[WARN]${C_RESET} %s\n" "$*"; }
err()  { printf "${C_RED}[FAIL]${C_RESET} %s\n" "$*" >&2; }
dim()  { printf "${C_DIM}%s${C_RESET}\n" "$*"; }

usage() {
  sed -n '2,17p' "$0" | sed 's/^# *//'
  exit 0
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="${2:?--port requires a value}"; shift 2 ;;
    --host) HOST="${2:?--host requires a value}"; shift 2 ;;
    --jobs) JOBS="${2:?--jobs requires a value}"; shift 2 ;;
    --quick|--skip-selfcheck) RUN_SELFCHECK=0; shift ;;
    --full-bench) BENCH_FLAG=""; shift ;;
    --no-browser) OPEN_BROWSER=0; shift ;;
    --force) FORCE=1; shift ;;
    -h|--help) usage ;;
    *) err "未知参数: $1"; usage ;;
  esac
done

# ---------------------------------------------------------------------------
# 0. OS / Python 探测
# ---------------------------------------------------------------------------
case "$(uname -s 2>/dev/null || echo unknown)" in
  MINGW*|MSYS*|CYGWIN*) IS_WINDOWS=1 ;;
  Darwin*)              IS_WINDOWS=0; IS_MAC=1 ;;
  *)                    IS_WINDOWS=0; IS_MAC=0 ;;
esac
IS_MAC="${IS_MAC:-0}"

find_python() {
  if [[ -n "${HCLK_PYTHON:-}" && -x "${HCLK_PYTHON}" ]]; then echo "$HCLK_PYTHON"; return 0; fi
  if [[ -x ".venv/Scripts/python.exe" ]]; then echo ".venv/Scripts/python.exe"; return 0; fi
  if [[ -x ".venv/bin/python" ]]; then echo ".venv/bin/python"; return 0; fi
  for candidate in python3.12 python3.11 python3 python py; do
    if command -v "$candidate" >/dev/null 2>&1; then
      if "$candidate" -c 'import sys; assert sys.version_info >= (3,10)' >/dev/null 2>&1; then
        echo "$candidate"; return 0
      fi
    fi
  done
  return 1
}

PY="$(find_python || true)"
if [[ -z "$PY" ]]; then
  err "未找到 Python >= 3.10。请先安装 Python 3.10+，或通过 HCLK_PYTHON=/path/to/python 指定。"
  exit 1
fi
ok "Python: $("$PY" -c 'import sys; print(sys.version.split()[0], "(" + sys.executable + ")")')"

# 统一依赖安装入口：优先 pip，其次 uv（uv 创建的 venv 默认不带 pip）
pip_install() {
  if "$PY" -m pip --version >/dev/null 2>&1; then
    "$PY" -m pip install -q "$@"
  elif command -v uv >/dev/null 2>&1; then
    uv pip install -q --python "$PY" "$@"
  else
    return 1
  fi
}

# ---------------------------------------------------------------------------
# 1. 虚拟环境 / 依赖
# ---------------------------------------------------------------------------
if [[ "$PY" != *".venv"* ]]; then
  say "创建项目虚拟环境 .venv ..."
  "$PY" -m venv .venv
  if [[ -x ".venv/Scripts/python.exe" ]]; then PY=".venv/Scripts/python.exe"; else PY=".venv/bin/python"; fi
  ok "虚拟环境已创建: $PY"
  say "安装核心依赖 (requirements.txt) ..."
  "$PY" -m pip install -q --upgrade pip >/dev/null 2>&1 || true
  pip_install -r requirements.txt || { err "依赖安装失败，请检查网络后重试。"; exit 1; }
fi

if ! "$PY" -c 'import torch' >/dev/null 2>&1; then
  warn "当前解释器缺少 PyTorch，尝试安装 ..."
  TORCH_INDEX="${HCLK_TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"
  pip_install torch --index-url "$TORCH_INDEX" || {
    err "PyTorch 安装失败。请手动执行: $PY -m pip install torch --index-url $TORCH_INDEX"
    exit 1
  }
fi
pip_install -r requirements.txt >/dev/null 2>&1 || true

# 注册 hclk 命令行入口（可选，失败不影响 Web 端）
if ! command -v hclk >/dev/null 2>&1; then
  pip_install -e . --no-deps >/dev/null 2>&1 || true
fi

# ---------------------------------------------------------------------------
# 2. 环境探测（PyTorch / CUDA / Triton）
# ---------------------------------------------------------------------------
ENV_JSON="$("$PY" - <<'PYEOF'
import json, sys
info = {"python": sys.version.split()[0], "executable": sys.executable}
try:
    import torch
    info["torch"] = torch.__version__
    info["cuda"] = bool(torch.cuda.is_available())
    if info["cuda"]:
        info["device"] = torch.cuda.get_device_name(0)
        info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
except Exception as exc:
    info["torch_error"] = str(exc)
try:
    import triton
    info["triton"] = getattr(triton, "__version__", "unknown")
except Exception:
    pass
print(json.dumps(info))
PYEOF
)"
PYTHON_VER="$("$PY" -c 'import json,sys; print(json.load(sys.stdin)["python"])' <<<"$ENV_JSON")"
TORCH_VER="$("$PY" -c 'import json,sys; print(json.load(sys.stdin).get("torch","MISSING"))' <<<"$ENV_JSON")"
CUDA_OK="$("$PY" -c 'import json,sys; print(1 if json.load(sys.stdin).get("cuda") else 0)' <<<"$ENV_JSON")"
TRITON_VER="$("$PY" -c 'import json,sys; print(json.load(sys.stdin).get("triton",""))' <<<"$ENV_JSON")"

echo "-------------------------------------------------------------------"
say "环境探测结果"
dim  "  Python   : $PYTHON_VER  ($PY)"
dim  "  PyTorch  : $TORCH_VER"
if [[ "$CUDA_OK" == "1" ]]; then
  DEVICE_NAME="$("$PY" -c 'import json,sys; print(json.load(sys.stdin).get("device",""))' <<<"$ENV_JSON")"
  VRAM="$("$PY" -c 'import json,sys; print(json.load(sys.stdin).get("vram_gb",""))' <<<"$ENV_JSON")"
  ok "  CUDA      : 可用 —— $DEVICE_NAME (${VRAM} GB)"
  dim "  Triton   : ${TRITON_VER:-未安装}  (Track 4 可跑真机 Benchmark；未安装 triton 时 T4 会提示)"
else
  warn "  CUDA      : 不可用 —— 自动降级 CPU 模式"
  dim  "              Track 0-3 共 20 题全量开启；Track 4 (Triton) 标记 [需要 CUDA 环境] 并优雅跳过"
fi
echo "-------------------------------------------------------------------"

# ---------------------------------------------------------------------------
# 3. 题库结构校验
# ---------------------------------------------------------------------------
say "校验 24 道题的资产完整性 ..."
STRUCT_OK=1
"$PY" - <<'PYEOF' || STRUCT_OK=0
import sys
from engine.curriculum import load_problems, validate_assets
issues = validate_assets()
hard = [i for i in issues if ": missing " in i]
problems = load_problems()
print(f"  题目总数: {len(problems)}   资产问题: {len(issues)}")
for issue in issues[:20]:
    print("   -", issue)
if len(problems) != 24:
    print(f"  [FAIL] manifest 题目数量应为 24，实际 {len(problems)}")
    sys.exit(1)
if hard:
    print("  [FAIL] 存在缺失的题库文件")
    sys.exit(1)
print("  [ OK ] 24 道题 × 6 个文件结构完整")
PYEOF
if [[ "$STRUCT_OK" != "1" && "$FORCE" != "1" ]]; then
  err "题库结构校验失败（可用 --force 跳过）"
  exit 1
fi

say "校验学习中心题库 (library/) ..."
LIB_OK=1
"$PY" - <<'PYEOF' || LIB_OK=0
from engine.learn import get_library
library = get_library()
totals = library.stats()
print(
    "  手撕讲义: {kernel}  |  Hot 100: {hot100}  |  VLM 面试题: {vlm}  |  专题讲义: {tutorials}  |  答疑: {qa}".format(**totals)
)
if library.load_errors:
    print("  [WARN] 加载告警:", "; ".join(library.load_errors[:4]))
if totals["hot100"] != 100 or totals["vlm"] != 83 or totals["tutorials"] < 4:
    print("  [FAIL] 学习中心题库不完整（期望 hot100=100, vlm=83, tutorials>=4）")
    raise SystemExit(1)
print("  [ OK ] 学习中心题库结构完整")
PYEOF
if [[ "$LIB_OK" != "1" && "$FORCE" != "1" ]]; then
  err "学习中心题库校验失败（可用 --force 跳过）"
  exit 1
fi

# ---------------------------------------------------------------------------
# 4. 题库自检（四重门禁真实判题）
# ---------------------------------------------------------------------------
if [[ "$RUN_SELFCHECK" == "1" ]]; then
  say "开始全量题库自检（reference ×24 + buggy ×48，jobs=$JOBS）..."
  dim  "  这是真实判题：每题在独立子进程中运行四重门禁，预计 1~3 分钟"
  if "$PY" tools/selfcheck.py --jobs "$JOBS" $BENCH_FLAG; then
    ok "自检全绿：reference 全部 PASSED，48 个静默 Bug 全部被精准拦截"
  else
    err "自检未通过！"
    if [[ "$FORCE" != "1" ]]; then
      err "已中止启动。修复后重试，或使用 --force 强制启动（不推荐）。"
      exit 1
    fi
    warn "--force 已启用，继续启动服务（刷题台会展示不可用的题目资产）"
  fi
else
  dim "  (--quick 模式：跳过自检，仅校验资产完整性)"
fi

# ---------------------------------------------------------------------------
# 5. 启动 Web 刷题台
# ---------------------------------------------------------------------------
mkdir -p data workspace/current workspace/mock
URL="http://localhost:${PORT}"
say "启动 Web 刷题台: ${URL}"

"$PY" -m engine.server --host "$HOST" --port "$PORT" --log-level warning &
SERVER_PID=$!

cleanup() {
  if kill -0 "$SERVER_PID" >/dev/null 2>&1; then
    say "正在停止服务 (pid=$SERVER_PID) ..."
    kill "$SERVER_PID" >/dev/null 2>&1 || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup INT TERM EXIT

# 等待 /api/health 就绪
READY=0
for _ in $(seq 1 60); do
  if "$PY" - "$PORT" >/dev/null 2>&1 <<'PYEOF'
import sys, urllib.request
port = sys.argv[1]
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1) as response:
        sys.exit(0 if response.status == 200 else 1)
except Exception:
    sys.exit(1)
PYEOF
  then
    READY=1
    break
  fi
  sleep 0.5
done

if [[ "$READY" != "1" ]]; then
  err "服务启动超时（端口 $PORT 可能被占用），请查看上方日志。"
  exit 1
fi
ok "服务已就绪 → ${URL}"
dim  "  学习中心: ${URL}/learn   |   API: ${URL}/api/health   |   停止: Ctrl+C"

if [[ "$OPEN_BROWSER" == "1" ]]; then
  if [[ "$IS_WINDOWS" == "1" ]]; then
    cmd.exe //c start "" "$URL" >/dev/null 2>&1 || true
  elif [[ "$IS_MAC" == "1" ]]; then
    open "$URL" >/dev/null 2>&1 || true
  else
    xdg-open "$URL" >/dev/null 2>&1 || true
  fi
fi

printf "\n${C_GREEN}============================================================${C_RESET}\n"
printf "${C_GREEN}  handcraft-llm-kernels 刷题台运行中: %s${C_RESET}\n" "$URL"
printf "${C_GREEN}  白板手撕: %s  （左侧选 Track，Ctrl/Cmd + Enter 提交四重门禁）${C_RESET}\n" "$URL"
printf "${C_GREEN}  学习中心: %s/learn  （24 讲义 + Hot 100 + VLM 面试题 + 答疑）${C_RESET}\n" "$URL"
printf "${C_GREEN}  Ctrl+C 停止服务${C_RESET}\n"
printf "${C_GREEN}============================================================${C_RESET}\n\n"

wait "$SERVER_PID"
