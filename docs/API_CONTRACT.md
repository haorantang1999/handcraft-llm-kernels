# Web 前端 API 契约（api-contract）

> 后端 `engine/server.py` 已实现。前端只允许写 `web/index.html`、`web/assets/**`。
> `web/vendor/monaco/**` 已离线内置（Monaco Editor 0.52.2，AMD 版本），**禁止修改/删除**。

启动本地服务（验证时用 8799，避免和最终 8765 冲突）：

```bash
cd handcraft-llm-kernels
$env:PYTHONIOENCODING="utf-8"
.venv\Scripts\python.exe -m engine.server --port 8799
# 打开 http://localhost:8799
```

---

## 1. Monaco Editor（必须严格按 SPEC §4 关闭 AI 补全）

页面里这样加载（无构建、无 CDN、完全离线）：

```html
<script src="/vendor/monaco/vs/loader.js"></script>
<script>
  require.config({ paths: { vs: "/vendor/monaco/vs" } });
  require(["vs/editor/editor.main"], function () {
    const editor = monaco.editor.create(document.getElementById("editor"), {
      value: "print('hello')",
      language: "python",
      theme: "vs-dark",
      automaticLayout: true,
      minimap: { enabled: false },
      fontSize: 14,
      tabSize: 4,
      lineNumbers: "on",
      scrollBeyondLastLine: false,
      renderWhitespace: "boundary",
      // —— 零 AI 白板：以下配置一个都不能少 ——
      quickSuggestions: false,
      suggestOnTriggerCharacters: false,
      parameterHints: { enabled: false },
      wordBasedSuggestions: "off",
      inlineSuggest: { enabled: false },
      snippetSuggestions: "none",
      acceptSuggestionOnEnter: "off",
      acceptSuggestionOnCommitCharacter: false,
      suggest: { showWords: false, showSnippets: false, preview: false },
      hover: { enabled: false },
      lightbulb: { enabled: "off" },
      codeLens: false,
      formatOnType: false,
      formatOnPaste: false,
      autoClosingBrackets: "always",
      tabCompletion: "off",
      occurrencesHighlight: "off",
    });
  });
</script>
```

**验收点**：页面加载后 `editor.getOptions()` 相关项应为关闭状态；按 `Ctrl+Space` 不应弹出补全；
参数提示/悬停文档不出现。可在控制台暴露 `window.__hclkEditor` 便于检查。

---

## 2. 页面布局（单页，左右两栏）

```
┌────────────────────────────────────────────────────────────────────────────┐
│ Topbar: 标题 | 环境徽章(CPU/GPU) | 今日待复习 N | 统计 | 模式开关            │
├───────────────────┬────────────────────────────────────────────────────────┤
│ 左侧导航 (320px)   │ 右侧上方：题目标题 + 倒计时 + [提交核验 Ctrl/Cmd+Enter] │
│ Track 0           │ ┌────────────────────────────────────────────────────┐   │
│  ├ T0-01 ✅白板 ✅排错🔁 │ Monaco Editor（零补全，高度约 55vh）            │   │
│ Track 1 ...       │ └────────────────────────────────────────────────────┘   │
│ 折叠: 战前数学卡片 │ 右侧下方：四重门禁终端面板 + 用例矩阵 + 防伪追问/打卡   │
└───────────────────┴────────────────────────────────────────────────────────┘
```

- 左侧按 Track 0-4 分组，显示：题号、标题、难度、白板徽章、排错徽章、`🔁` 今日待复习标记。
- 模式开关：`白板手撕` / `静默排错` / `45分钟模拟考`；切换时重新拉题。
- 折叠面板「战前数学与维度卡片」：只展示 `core_formula` / `io_contract` / `roofline` / `banned_calls`
  （纯文本 + `<pre>`），**绝不展示任何实现代码**。
- 右侧上方：题目签名、限时、倒计时（到 0 变红但不强制中断）、提交按钮、`Ctrl/Cmd+Enter` 快捷键。
- 右侧下方：四重门禁终端。每道门显示状态（PASS/FAIL/SKIPPED/PENDING）、诊断文本；
  `SHAPE_ERROR` 时高亮 `shape_expected` vs `shape_actual` 的维度对比；
  显示 `max_abs_diff`、`grad_max_abs_diff`、Gate4 的 impl/ref 耗时与 speedup；
  `case_results` 渲染成表格（case / kind / stage / max_abs_diff / detail）。
- 判题返回 `PASSED` 时：自动弹出「面试官底层防伪追问卡」（拉 `/api/defense/{id}`，
  question 折叠、点开看 answer/calculation），底部三个熟练度按钮 生疏/一般/熟练 → `POST /api/mastery`，
  打卡成功后刷新左侧徽章与复习标记。
- 判题返回 `SKIPPED_CUDA`：显示黄色提示"Track 4 需要 CUDA，本项目已优雅跳过"，不弹追问卡。
- 失败时：显示诊断 + 「放弃并查看参考实现」按钮（→ `POST /api/surrender`，渲染 reference 代码与根因）。

---

## 3. HTTP API（全部同源，`fetch` 即可）

### GET `/api/health`
```json
{"status":"ok","version":"0.1.0",
 "environment":{"torch_version":"2.15.0+cpu","cuda_available":false,"gpu_label":"CPU 回退模式…","python_executable":"…"},
 "problem_count":24,"asset_ready":true}
```

### GET `/api/curriculum`
```json
{"version":"0.1.0","environment":{...},
 "tracks":[{"id":"T0","name":"AI Infra 工程与高频数据结构…","requires_cuda":false,
   "problems":[{"id":"T0-01","track":"T0","slug":"lru_kv_block_evictor","title":"…",
     "difficulty":"Medium","time_limit_min":20,"requires_grad":false,"requires_cuda":false,
     "dir_name":"T0-01_lru_kv_block_evictor","silent_bug_count":2,"edge_case_count":3,
     "state":{"handcraft_passed":false,"bughunt_passed":false,"best_time_sec":null,
              "efactor":2.5,"interval_days":0,"next_review_at":null,"last_grade":null,"due":true}}]}],
 "stats":{"total_attempts":0,"total_passed":0,"pass_rate":0.0,"solved_handcraft":0,
          "solved_bughunt":0,"due_reviews":0,"verdicts":{},"modes":{},"avg_pass_duration_sec":null,
          "last_attempt_at":null},
 "due_problems":["T1-01"],"verdict_labels":{...},"quality_labels":{"rusty":"生疏","normal":"一般","fluent":"熟练"}}
```

### GET `/api/problem/{id}?mode=handcraft|bughunt|mock&variant=1|2`
```json
{"problem":{"id":"T1-01","track":"T1","slug":"…","title":"…","difficulty":"Easy",
  "time_limit_min":20,"requires_grad":true,"requires_cuda":false,
  "signature":"class RMSNormSwiGLUBlock …","banned_calls":["F.rms_norm","nn.RMSNorm","F.silu"],
  "edge_cases":["…","…"],"core_formula":"…","io_contract":{"inputs":[…],"outputs":[…]},
  "roofline":"…","defense_question_count":3,
  "mode_timers":{"handcraft":20,"bughunt":15,"mock":45}},
 "mode":"handcraft","variant":null,"timer_sec":1200,"code":"<starter 或 buggy 源码>",
 "filename":"T1-01_rmsnorm_and_swiglu.py","language":"python",
 "cuda_blocked":false,"cuda_note":"",
 "hint_policy":{"reference_locked":true,"defense_locked":false,"allow_surrender":true}}
```
`mode=bughunt&variant=2` 返回 `buggy_2.py` 源码，`timer_sec=900`。不返回任何 bug 根因/标题。

### POST `/api/judge`
请求：
```json
{"problem_id":"T1-01","code":"<完整 python 文件>","mode":"handcraft",
 "variant":null,"duration_sec":321}
```
`mode` 取值：`handcraft` | `bughunt`（配合 varint 1/2，也可 `bug_hunt_1`）| `mock`。
响应（核心）：
```json
{"verdict":"PASSED|FORBIDDEN_API|SHAPE_ERROR|NUMERICAL_FAIL|GRAD_FAIL|RUNTIME_ERROR|TIMEOUT|SKIPPED_CUDA|ASSET_ERROR",
 "verdict_label":"通过全部门禁","problem_id":"T1-01","title":"…","track":"T1",
 "mode":"handcraft","variant":null,"requires_grad":true,"requires_cuda":false,
 "duration_sec":321,"compute_elapsed_sec":0.02,
 "max_abs_diff":0.0,"grad_max_abs_diff":0.0,
 "error_summary":null,
 "environment":{"torch":"2.15.0+cpu","cuda_available":false,"device":"cpu","device_name":null,"python":"…"},
 "gates":{
   "gate1":{"key":"gate1","title":"Gate 1 · AST 静态反作弊","status":"PASS","detail":"…","violations":[]},
   "gate2":{"key":"gate2","title":"Gate 2 · 形状与极端边界契约","status":"PASS","detail":"…","cases":[
      {"case":"normal_aligned","kind":"normal","stage":"ok","ok":true,"max_abs_diff":0.0,"note":"…","detail":"aligned: …"}]},
   "gate3":{"key":"gate3","title":"Gate 3 · 数值精度与反向梯度","status":"PASS","detail":"…",
            "forward_max_abs_diff":0.0,"grad_max_abs_diff":0.0},
   "gate4":{"key":"gate4","title":"Gate 4 · 性能与显存账本","status":"PASS","detail":"cpu 中位耗时 impl=0.18 ms / ref=0.15 ms · 1.2x vs ref",
            "impl_ms":0.18,"ref_ms":0.15,"speedup":1.2,"impl_peak_mb":0.01,"ref_peak_mb":0.01,"device":"cpu"}},
 "case_results":[{"case":"normal_aligned","kind":"normal","seed":1,"stage":"ok","ok":true,
   "detail":"…","max_abs_diff":0.0,"max_rel_diff":0.0,"grad_max_abs_diff":0.0,
   "shape_expected":{"shape":[2,16,64],"dtype":"torch.float32"},
   "shape_actual":{...},"impl_ms":0.2,"ref_ms":0.18,"mismatches":[]}],
 "attempt_id":12,
 "mastery":{"handcraft_passed":true,"bughunt_passed":false,"best_time_sec":321,"next_review_at":null},
 "unlocked":{"defense":true,"reference_viewable":true}}
```
失败时 `verdict` 为对应码，`error_summary` 是一行中文诊断（含 `max_abs_diff` / 维度对比），
`gates` 中未执行的门为 `SKIPPED`。前端**不要**解析 `console_output`。

### GET `/api/defense/{id}`
```json
{"problem_id":"T1-01","title":"…","defense_qa":[
  {"question":"…","answer":"…","calculation":"…"}]}
```
（PASSED 后调用；`calculation` 可能为空）

### POST `/api/mastery`
```json
{"problem_id":"T1-01","grade":"rusty|normal|fluent"}
→ {"problem_id":"T1-01","mastery":{"efactor":2.36,"interval_days":6,"repetitions":2,
   "next_review_at":"2026-12-20T…","quality":5,"grade":"fluent"},"label":"熟练"}
```

### POST `/api/surrender`
```json
{"problem_id":"T1-03","mode":"handcraft","variant":1}
→ {"problem_id":"T1-03","title":"…","reference_code":"<参考实现>",
   "defense_qa":[…],
   "silent_bugs":[{"variant":1,"title":"…","root_cause":"…","symptom":"…","detection":"…"}],
   "buggy_code":"<仅 bug hunt 模式返回>"}
```

### GET `/api/stats?limit=20`
```json
{"stats":{...},"environment":{...},
 "tracks":[{"track":"T0","name":"…","total":4,"handcraft_passed":1,"bughunt_passed":0}],
 "recent_attempts":[{"id":1,"problem_id":"T1-01","mode":"handcraft","verdict":"PASSED",
   "duration_sec":321,"max_abs_diff":0.0,"created_at":"2026-12-14 15:00:00"}],
 "due_problems":[…]}
```

### GET `/api/mock`
```json
{"paper_id":"ab12cd34ef","duration_sec":2700,
 "rules":["…","…","…"],
 "problems":[{"problem":{...同 /api/problem.problem...},"code":"<starter>",
   "filename":"T0-01_….py","timer_sec":2700,"role":"Track 0 工程数据结构"}, {...}]}
```
模拟考模式：左侧锁定其它题（或允许浏览但不显示答案）；右侧展示套卷内两道题的编辑器（可用 Tab 切换），
顶部 45:00 倒计时（到 0 自动交卷提示）；参考答案/防伪追问按钮禁用；
交卷 = 对每题依次 `POST /api/judge`（mode="mock"），最后弹出核验报告（总耗时、失败次数、各题 verdict）。

### 其它
- `GET /api/attempts?limit=30` → `{"attempts":[…]}`；`GET /api/attempts/{attempt_id}` → 含 `submitted_code`。
- 静态资源：`/static/app.css`、`/static/app.js`（`web/assets/` 目录）；Monaco 在 `/vendor/monaco/vs/**`。
- 404/500 返回 `{"detail":"…"}`。

---

## 4. 前端实现要求

1. **零构建**：纯 HTML + CSS + 原生 JS（ES2020），不用 React/Vite/CDN/外部字体。
2. **Monaco 零补全配置**：见 §1；切换题目只 `editor.setValue(code)`，保留 undo 历史可 `setValue` 后 `pushUndoStop`。
3. **倒计时**：`setInterval` 每秒刷新，`mm:ss`，≤5 分钟变红；模式切换/题目切换时重置。
4. **提交**：按钮 + `Ctrl/Cmd + Enter`；提交期间禁用按钮并显示 "JUDGING…"；失败/异常要 toast 提示。
5. **四门禁终端**：深色终端风格（等宽字体、Gate 1-4 逐行、状态色 PASS 绿 / FAIL 红 / SKIPPED 黄），
   失败时把 `error_summary` 与 `case_results[].detail` 原样呈现（保留维度对比字符串）；
   `max_abs_diff` 用等宽数字突出。可加"复制报错"按钮。
6. **防伪追问卡**：PASSED 后弹出（modal 或右侧面板），question 列表，点击展开 answer/calculation；
   底部熟练度按钮，POST 成功后 toast + 刷新 curriculum（徽章/复习标记）。
7. **今日待复习**：顶栏显示数量；左侧按 `state.due` 显示 🔁；点击可筛选？可选。
8. **模式切换**：
   - 白板手撕：`GET /api/problem?mode=handcraft`；
   - 静默排错：`GET /api/problem?mode=bughunt&variant=1|2`（随机或界面选 1/2）；
   - 模拟考：`GET /api/mock`，见上。
9. **无 AI 提示**：编辑器不渲染任何 inlay hint / 自动补全；「战前数学卡片」只含公式与 shape。
10. **T4 无 CUDA**：题目条目显示 `[需要 CUDA]` 徽章；提交后 `SKIPPED_CUDA` 用黄色面板说明。
11. **可访问性/细节**：中文 UI、深色主题、无横向滚动、窄屏可折叠左侧导航；刷新页面自动选中上次题目
    （`localStorage` 记录 lastProblemId）。
12. **错误兜底**：`fetch` 失败显示可读错误；不出现未捕获 Promise 异常（加 `window.onerror` toast）。

## 5. 自检清单（必须做）

1. `node --check web/assets/app.js` 通过（Node 路径见下）。
2. 启动服务 `--port 8799`，用 node/curl 验证：
   - `GET /` 返回 200 且 HTML 含 `monaco` 与 `vendor/monaco/vs/loader.js`；
   - `GET /api/curriculum` 200；`GET /api/problem/T1-01?mode=handcraft` 200 且 `code` 含 `NotImplementedError`；
   - `POST /api/judge` 用 T1-01 的 reference.py 内容提交 → `verdict == "PASSED"`（可直接读
     `problems/T1-01_rmsnorm_and_swiglu/reference.py` 内容作为 code）；
   - `POST /api/judge` 用 starter.py 提交 → 非 PASSED；
   - `GET /api/defense/T1-01` 200；`POST /api/mastery` 200；
   - `GET /api/mock` 200 且 `problems` 长度 2。
3. 检查 `/vendor/monaco/vs/loader.js` 可访问（200）。
4. 完成后关闭测试服务进程。
