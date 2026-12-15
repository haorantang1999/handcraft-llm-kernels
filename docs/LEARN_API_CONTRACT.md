# 学习中心前端契约（`/learn`）

> 学习中心是独立于白板刷题台的第二个页面：**教学 + 题解 + 答疑 + 题库练习**。
> 本文件是前端实现（`web/learn.html` + `web/assets/learn.css` + `web/assets/learn.js`）的唯一规范。
> 后端实现见 `engine/learn.py` 与 `engine/server.py`；数据契约见 `docs/LIBRARY_CONTRACT.md`。

## 1. 页面与技术约束

- **独立页面**：`GET /learn` 返回 `web/learn.html`；主白板顶栏会加「📚 学习中心」链接跳转过来；
  学习中心顶栏有「← 返回白板刷题台」链接回 `/`。
- **零构建、无 CDN、无外部字体**：纯 HTML + CSS + 原生 JS（ES2020）；所有依赖已离线内置：
  - Monaco Editor：`/vendor/monaco/vs/loader.js`（学习中心仅用于 Hot 100「练习」编辑器与代码高亮；**同样必须关闭全部 AI 补全/参数提示**）
  - marked：`/vendor/marked/marked.min.js`（全局 `marked.parse`，MIT）
  - KaTeX：`/vendor/katex/katex.min.js`、`/vendor/katex/katex.min.css`、`/vendor/katex/contrib/auto-render.min.js`（全局 `renderMathInElement`，MIT；字体在 `/vendor/katex/fonts/`）
  - 禁止修改 `web/vendor/**`；如需额外文件请自行放入 `web/assets/`。
- 深色主题、中文 UI，与现有白板（`web/assets/app.css`）同一套色板：
  `--bg:#0a0e13; --panel:#111923; --border:#1e2b3a; --text:#d8e3ef; --accent:#4ea1ff; --pass:#37d67a; --fail:#ff5b6e; --warn:#ffc857; --violet:#b48cff`，
  等宽字体 `--mono`。可复制 app.css 的变量或在自己的 CSS 中重定义。
- 左导航 + 右侧内容两栏；窄屏（≤900px）左侧变抽屉/可折叠；1600×1000 桌面视口下信息密度高、无横向滚动。
- **不要修改** `web/index.html`、`web/assets/app.css`、`web/assets/app.js`、`engine/**`、`library/**`、`problems/**`（主白板链接与 CSS 由 lead 添加）。你只写 `web/learn.html`、`web/assets/learn.css`、`web/assets/learn.js`（以及可在 `web/assets/` 下新增必要的辅助文件）。

## 2. 信息架构（三大 Tab）

顶栏：品牌「📚 学习中心 · handcraft-llm-kernels」+ 全局搜索框 + 统计徽章（已学习/收藏/题库数量）+「← 返回白板」按钮。

左侧栏包含：

1. **题库学习**（默认）：
   - 分类：全部 / 手撕算子（24） / LeetCode Hot 100（100） / VLM 面试题（83） / 专题讲义（5）
   - 二级筛选：
     - Hot 100：专题 `pattern`（哈希、双指针、滑动窗口…）与难度（Easy/Medium/Hard）
     - VLM：`vlm_category`（基础概念、视觉编码器…）与难度
     - 手撕算子：Track（T0-T4）
   - 搜索框（按标题/标签/摘要过滤；可调用 `/api/learn/search?q=`）
   - 题目列表：标题、副标题（题号/分类/Track）、难度徽章、标签、进度图标（✓ 已学习 / ★ 收藏 / 未读圆点）；当前项高亮。
   - VLM 列表可显示 `VLM` 前缀；Hot 100 显示题号（如 `1. 两数之和`）。
2. **答疑中心**：
   - 子分类：全部 / VLM 面试题 / 手撕题防伪追问 / Hot 100 题解追问 / 通用答疑（数量来自 `qa_categories`）
   - 搜索框（问题/答案关键词，可调用 `/api/learn/qa?q=&category=`）
   - 「知识库检索」输入框：输入自然语言问题 → `GET /api/learn/ask?q=` → 展示 Top N 片段（标题、来源类别、片段、来源跳转）。
   - Q&A 卡片列表：问题（点击展开答案）、来源、难度/标签；VLM 卡片可展开「答题要点 / 追问」。
3. **我的笔记**：
   - 新增提问/笔记表单：问题（必填）、我的理解/笔记（可选）、关联 item（可选下拉，或从当前 item 带入）、分类。
   - 列表：未解决在前；可编辑、标记已解决、删除（对应 `/api/learn/notes`）。
   - 空状态提示。

## 3. 题库学习内容区（右侧）

根据 `item.category` 渲染不同视图；所有 item 顶部有统一 header：
- 面包屑（分类 / 题号或 Track）
- 标题、难度/标签、来源（repo + license + 原题链接；来源可折叠）
- 操作按钮：`★ 收藏`、`✓ 标记已学习`（调用 `POST /api/learn/progress`）、复制链接
- 进度：已学习/收藏/浏览次数

### 3.1 `kernel`（24 道手撕题）
- 顶部 tab 或锚点：`教学讲义` / `参考实现` / `静默 Bug 复盘` / `防伪追问` / `去练习`
- 默认展示 `lecture_md`（由 KaTeX 渲染公式、代码块由 Monaco colorize 高亮）。
- 侧边/下方操作：`去白板手撕`（`links.whiteboard`）、`去静默排错`（`links.bughunt`）、`查看参考实现`（直接在当前页展示 `reference_code`，学习中心不锁答案）。
- 参考实现：只读代码（Monaco readOnly 或 colorize），带复制按钮。
- Bug 复盘：`buggies[]`（variant/title/root_cause/symptom/detection/code），每个可折叠展开，展示根因与代码（学习模式允许看答案）；可提示「排错模式中这些内容会被隐藏」。
- 防伪追问：`defense_qa[]`（question 可折叠，answer + calculation）。
- 若 `lecture_md` 为空，显示提示"讲义生成中" + 参考实现/防伪追问兜底。

### 3.2 `hot100`（100 题）
- Tab：`题目` / `题解精讲` / `参考代码` / `练习` / `测试用例`
- 题目：`statement_md`（含示例、输入输出契约、ACM 规范）。
- 题解：`explanation_md`（含一句话思路、推导、关键步骤、边界、复杂度、面试追问、关联题目）。
- 参考代码：`solution_py` 为主（只读、Python 高亮、复制）；可选切换 `solution_acm_py` / `solution_cpp`（若存在）。
- 测试用例：`tests.core` 表格（# / 输入 / 期望输出），`tests.acm` 示例（若存在）。
- **练习**：
  - Monaco 编辑器（`readOnly:false`，**必须关闭全部 AI 补全**，与白板同样的零补全配置；默认加载 `starter_py`，可点「重置为模板」；可点「填入参考解」——学习模式允许）。
  - 按钮：`运行测试`（提交候选代码 → `POST /api/learn/run {problem_id, code, mode:"candidate"}`）、`只跑参考解`（`POST /api/learn/run {problem_id, mode:"reference"}`）。
  - 结果面板：verdict（PASSED/WRONG_ANSWER/RUNTIME_ERROR/TIMEOUT）、`passed_count/total`、`elapsed_ms`；逐用例表格（# / 状态 / 输入 / 期望 / 实际 / 错误）；失败时高亮首个失败用例；`error_summary` 显示在顶部。
  - 运行中禁用按钮并显示 spinner；超时/后端错误 toast。
- 练习状态（代码草稿）可存 `localStorage`（按 item id 分键）；不是必须，但刷新不丢更友好。

### 3.3 `vlm`（83 题）
- 展示 `title`（面试官问题）、分类/难度/标签、来源。
- `key_points`（答题要点，3~4 条）以卡片/列表展示。
- `answer_md`：默认显示；提供**「遮住答案 / 显示答案」自测开关**（遮住时显示提示"先自己口述 30 秒，再展开对照"）。
- `follow_ups`（1~2 条面试官追问）：可折叠展开答案。
- `related_items`：关联手撕题卡片（点击可跳到 `/learn?item=T1-03`）；来源链接（GitHub / license）。
- 该分类没有代码练习；底部可提示「去 24 道手撕题里练对应的代码题」。

### 3.4 `tutorials`（专题讲义）
- 展示 `content_md`（长文，按 KaTeX + 代码高亮渲染；目录/锚点可选）；顶部显示阅读时长、来源；支持「收藏/已学习」。
- 深链：`/learn?item=DOC001`。

## 4. HTTP API（后端已实现 / 以实际为准）

所有接口同源、JSON；错误返回 `{"detail": "..."}`。

### GET `/api/learn/catalog`
```json
{
  "categories": [
    {"key":"all","title":"全部学习内容","short":"全部","icon":"◈","count":212},
    {"key":"kernel","title":"手撕算子 · 四重门禁","short":"手撕算子","icon":"⌨","count":24},
    {"key":"hot100","title":"LeetCode Hot 100","short":"Hot 100","icon":"🧩","count":100},
    {"key":"vlm","title":"VLM 多模态面试题","short":"VLM 面试题","icon":"👁","count":83},
    {"key":"tutorials","title":"专题讲义","short":"专题讲义","icon":"📖","count":5}
  ],
  "items": [
    {
      "id":"T1-03","category":"kernel","title":"带 Causal Mask 的 Grouped-Query Attention (GQA)",
      "subtitle":"T1 · Medium","difficulty":"Medium","track":"T1",
      "tags":["attention","GQA","causal mask"],"summary":"...",
      "number":null,"pattern":null,
      "has_code":true,"has_practice":true,"has_lecture":true,"has_tests":true,
      "requires_cuda":false,"requires_grad":true,"time_limit_min":25,
      "reading_min":12,
      "source":{"repo":"handcraft-llm-kernels","license":"MIT","url":""},
      "progress":{"learned":false,"favorite":false,"view_count":0,"last_viewed_at":null}
    },
    {
      "id":"LC001","category":"hot100","title":"两数之和","subtitle":"1. 两数之和",
      "difficulty":"Easy","tags":["数组","哈希","哈希表"],"summary":"...","number":1,
      "pattern":"哈希表","topics":["数组","哈希"],"freq":{"rank":14,"value":305},
      "has_code":true,"has_practice":true,"reading_min":6,
      "source":{"repo":"Hubert-hwk/hot100-judge","url":"https://leetcode.cn/problems/two-sum/","license":"MIT","commit":"038c0b5..."},
      "progress":{...}
    },
    {
      "id":"VLM001","category":"vlm","title":"多模态模型和纯文本 LLM，架构上差在哪？",
      "subtitle":"基础概念","difficulty":"Easy","vlm_category":"基础概念","section":"一、多模态的基本盘",
      "tags":["架构","编码器","映射器","LLM"],"summary":"...",
      "has_code":false,"has_practice":false,"reading_min":4,
      "source":{"repo":"km1994/AIGC-Interview-Book","license":"GPL-3.0",...},
      "related_items":["T1-03","T1-06"],"progress":{...}
    },
    {
      "id":"DOC001","category":"tutorials","title":"算法手撕模板手册","subtitle":"算法模板",
      "summary":"...","reading_min":30,"order":1,"tutorial_category":"算法模板",
      "source":{...},"progress":{...}
    }
  ],
  "patterns":[{"name":"动态规划","count":13}, ...],
  "vlm_categories":[{"name":"基础概念","count":10}, ...],
  "qa_categories":[{"key":"all","title":"全部答疑","count":167}, {"key":"vlm",...}, ...],
  "totals":{"items":212,"kernel":24,"hot100":100,"vlm":83,"tutorials":5,"qa":597,"search_sections":2267},
  "load_errors":[],
  "sources":[{"key":"hot100","markdown":"...","path":"library/sources/hot100/SOURCE.md"}, ...]
}
```
> `items` 可能很大（211 条），首次加载可显示 loading；搜索/筛选建议前端本地完成（标题/标签/摘要），也可用 `/api/learn/search`。

### GET `/api/learn/item/{item_id}`
返回对应 category 的完整详情；除公共字段外：

- kernel：`lecture_md`, `reference_code`, `starter_code`, `buggies[]`, `defense_qa[]`, `meta{signature,core_formula,io_contract,roofline,edge_cases,banned_calls,tags}`, `links{whiteboard,bughunt}`, `progress`
- hot100：`statement_md`, `explanation_md`, `solution_py`, `solution_acm_py`, `solution_cpp`, `starter_py`, `starter_acm_py`, `tests{core,acm}`, `core`, `compare`, `source_url`, `links{practice}`, `progress`
- vlm：`answer_md`, `key_points[]`, `follow_ups[]`, `related[]`（已解析的关联 item 摘要）, `progress`
- tutorials：`content_md`, `source_url`, `progress`

404：`{"detail":"未知学习条目 ..."}`。
> 每次 GET 会记录一次浏览（`view_count` + `last_viewed_at`），忽略即可。

### GET `/api/learn/qa?q=&category=all|vlm|kernel|hot100|general&limit=200`（最大 1000）
```json
{
  "query":"", "category":"all", "total":167,
  "categories":[{"key":"all","title":"全部答疑","count":167}, ...],
  "items":[{
    "id":"QA-VLM001","category":"vlm","category_label":"VLM 面试题",
    "question":"...", "answer":"**答题要点**\n- ...\n\n...",
    "tags":["..."], "difficulty":"Easy", "follow_ups":[{"question":"...","answer":"..."}],
    "source":{"item_id":"VLM001","item_category":"vlm","item_title":"...","label":"...","url":"..."}
  }]
}
```
> 不传 `q`/`category` 时返回全部（可能 ~170 条，注意前端虚拟化/分页可自行截断展示，或每次只渲染前 N 条 + "加载更多"）。

### GET `/api/learn/ask?q=<自然语言>&limit=6`
```json
{
  "query":"GQA 的 KV Cache 怎么算",
  "results":[{
    "item_id":"T1-03","item_category":"kernel","item_category_label":"手撕算子",
    "item_title":"带 Causal Mask 的 Grouped-Query Attention (GQA)",
    "heading":"6. 面试防伪追问","snippet":"…","score":8.12,"item_url":"/learn?item=T1-03"
  }],
  "tips":"本地知识库检索：来自 24 题教学讲义、Hot 100 题解、VLM 面试题与专题讲义；点击结果可跳转原文。"
}
```

### GET `/api/learn/search?q=&category=&limit=50`
返回 `{"query","category","total","items":[摘要...]}`（标题/标签/摘要匹配）。

### 进度
- `GET /api/learn/progress` → `{"items":{"LC001":{"learned":true,"favorite":false,"view_count":2,"last_viewed_at":"..."}, ...}}`
- `POST /api/learn/progress` body `{"item_id":"LC001","learned":true,"favorite":null}` → 返回更新后的条目进度（字段可选，null 表示不改）。
- 学习页操作后同步更新左侧列表的 ✓/★ 图标与顶栏统计。

### 笔记 / 提问
- `GET /api/learn/notes?limit=200` → `{"notes":[{id,item_id,category,question,note,resolved,created_at,updated_at}]}`
- `POST /api/learn/notes` body `{"question":"...","note":"...","item_id":"T1-03","category":"我的提问"}` → `{"note":{...}}`
- `PATCH /api/learn/notes/{id}` body `{"question":"...","note":"...","resolved":true}` → `{"note":{...}}`
- `DELETE /api/learn/notes/{id}` → `{"ok":true,"id":3}`

### Hot 100 练习运行
- `POST /api/learn/run` body `{"problem_id":"LC001","code":"<python>","mode":"candidate"}` 或 `{"problem_id":"LC001","mode":"reference"}`（`code` 可省略）
```json
{
  "problem_id":"LC001","mode":"candidate","verdict":"WRONG_ANSWER","passed":false,
  "total":5,"passed_count":0,"elapsed_ms":8.2,
  "error_summary":null,
  "cases":[{"index":0,"passed":false,"input":"nums=[2,7,11,15], target=9",
            "expected":"[0, 1]","actual":"[0, 0]","error":null}]
}
```
`verdict`：`PASSED | WRONG_ANSWER | RUNTIME_ERROR | TIMEOUT | NOT_FOUND | ASSET_ERROR`。
后端可能返回 400/404/503（如题库未生成/参数错误），前端需展示 `detail`。
> 仅在 Hot 100 item 的练习 tab 使用；`mode` 缺省为 `candidate`（有 code 时），无 code 时可用 `reference`。

## 5. 交互与体验要求

1. **深链**：支持 `/learn?item=LC001`、`/learn?item=T1-03&tab=reference`、`/learn?item=VLM005`；`?view=qa` 打开答疑中心；`?view=notes` 打开我的笔记；`?item=...` 默认题库学习。切换 item 更新 `history.replaceState` 的 `item` 参数；刷新可恢复；无参数时默认选第一个 kernel 题（或上次 localStorage；深链优先）。
2. **Markdown/数学/代码渲染**：
   - 用 `marked.parse` 渲染 Markdown；渲染后用 `renderMathInElement(el, {delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}], throwOnError:false})` 渲染公式（注意：代码块/行内代码不要被数学渲染；auto-render 默认忽略 `pre/code`）。
   - 代码块：给 `<code class="language-python|python">` 用 `monaco.editor.colorize(code, lang, {tabSize:4}).then(html => ...)` 配色（Monaco 已加载；若 colorize 未就绪/失败则退回纯 `<pre>`）；给代码块加复制按钮与语言标签。不要因为代码高亮阻塞正文渲染。
   - 表格、引用、列表、`<details>`（原生折叠）要保留/美化；`<details>` 由 marked 原样输出即可。
   - XSS：markdown 来自本地可信资产，但仍建议 escape 标题/标签等动态文本；不要用 `innerHTML` 直接插入后端返回的纯文本字段（除 markdown 渲染结果外）。注意 `marked.parse` 输出 HTML，避免在标题中注入。
3. **KaTeX 字体**：`/vendor/katex/fonts/*.woff2` 自动由 CSS 加载；确认能显示公式（如有加载问题，检查 CSS 相对 url）。
4. **状态与错误**：加载态 skeleton/spinner；fetch 失败 toast；空题库/空搜索提示；按钮 loading 防重复提交；`window.__hclkLearn` 暴露状态便于自动化验收（如 `{appState, openItem, loadCatalog, runPractice, renderMarkdown}`）。
5. **性能**：211 条 item 列表直接渲染没问题；VLM 83 + QA 167 条可分段/虚拟滚动可选；大讲义（DOC004 225KB）详情按需加载，避免首屏加载。
6. **响应式**：≥1440px 两栏（左 340px）；900-1440px 左栏 280px；<900px 左栏抽屉 + 顶栏汉堡按钮。
7. **主白板返回**：顶栏「← 返回白板」→ `/`；学习中心打开后不影响主白板状态（主白板链接由 lead 添加）。
8. **可访问性**：按钮 `aria-label`、键盘可操作、焦点可见；颜色对比度足够；不依赖 emoji 表达唯一信息。

## 6. 验收清单（必须实测并汇报证据）

启动服务（用 8799 测试端口，勿占用 8765；结束后关闭）：
```powershell
cd handcraft-llm-kernels
$env:PYTHONIOENCODING="utf-8"
.venv\Scripts\python.exe -m engine.server --port 8799
```
用 node/curl/fetch 或 headless Chrome 验证：
- `GET /learn` → **200**，HTML 引用 `/static/learn.css`、`/static/learn.js`、`/vendor/marked/marked.min.js`、`/vendor/katex/katex.min.js`、`/vendor/katex/contrib/auto-render.min.js`、`/vendor/monaco/vs/loader.js`；不引用任何 CDN/外链。
- `GET /api/learn/catalog` → 200；tracks/categories 数量：kernel=24、hot100=100、vlm=83、tutorials=5（若数据尚未生成完毕，记录实际值并说明）。
- `GET /api/learn/item/T1-03`、`/api/learn/item/LC001`、`/api/learn/item/VLM001`、`/api/learn/item/DOC001` → 200 且字段齐全；`lecture_md`/`explanation_md`/`answer_md`/`content_md` 非空。
- `GET /api/learn/qa` → 200 且 `items` 非空；`GET /api/learn/ask?q=GQA%20KV%20Cache` → results 非空且含 `item_url`。
- `POST /api/learn/progress {"item_id":"LC001","learned":true,"favorite":true}` → 200；`GET /api/learn/progress` 含该条；`GET /api/learn/catalog` 中 LC001 的 progress 更新。
- `POST /api/learn/notes` → 201/200；`PATCH`、`DELETE` 正常；重启服务后笔记仍在（SQLite）。
- `POST /api/learn/run {"problem_id":"LC001","mode":"reference"}` → 200 且 `verdict=PASSED`、`passed_count==total`；用错误候选 → `WRONG_ANSWER`；用 `def twoSum(nums,target): raise RuntimeError('x')` → `RUNTIME_ERROR`。
- 用 headless Chrome（CDP 或 `--screenshot`）加载 `/learn?item=LC001`、`/learn?item=T1-03`、`/learn?item=VLM001`、`/learn?view=qa`，确认页面实际渲染出内容、无 JS 报错；可保存截图到 `data/learn_*.png` 供 lead 检查（非交付物）。
- `node --check web/assets/learn.js` 通过。
- 结束时关闭 8799 测试服务。

## 7. 写入范围
只允许写 `web/learn.html`、`web/assets/learn.css`、`web/assets/learn.js`（可在 `web/assets/` 下新增 `learn-*.js/css`）。禁止修改 `web/vendor/**`、`web/index.html`、`web/assets/app.*`、`engine/**`、`library/**`、`problems/**`、`docs/**`。
如发现后端字段缺失/契约不一致，汇报 lead，不要擅自改后端。
