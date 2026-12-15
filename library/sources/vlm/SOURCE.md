# VLM 题库、专题讲义与通用答疑 · 来源与许可证说明

> 本文档记录 `library/vlm/`（83 道 VLM 面试题）、`library/tutorials/`（4 篇第三方导入讲义 DOC001–DOC004，
> 以及本项目原创的学习路线 DOC005）
> 与 `library/qa/general.yaml`（通用答疑）的上游来源、抓取 commit、转换方式与许可证归属。
> 本项目仅作**本地个人学习**用途收录这些第三方内容，不声称对其拥有原创版权。

## 1. 抓取信息

- **抓取日期**：2026-12-15（Asia/Shanghai）
- **抓取方式**：上游仓库完整克隆到 `.tmp/repos/`，按 `docs/LIBRARY_CONTRACT.md` §3–§5 用脚本离线解析；
  commit 已用 `git rev-parse HEAD` 与上游 `HEAD` 逐一核对，与契约固定值一致。
- **上游快照**（不随上游后续提交自动更新）：

| 用途 | 仓库 | 路径 | commit | 许可证 |
|---|---|---|---|---|
| VLM 面试题 VLM001–VLM072 | `km1994/AIGC-Interview-Book` | `26_Multimodal/readme.md` | `34966dae0672c56ac6a4486dc32251b164decc8d` | GPL-3.0 |
| 专题讲义 DOC001–DOC003 | `Haotian14/Algorithm-Review-Handbook` | `docs/08-coding-leetcode.md`、`docs/06-cv-multimodal.md`、`docs/04-llm.md` | `d96293cccfa40cf5bb3abf8f71bd6fbe94f2efcb` | MIT |
| VLM 面试题 VLM073–VLM083 | `QiZishi/Autumn-Recruitment-Tutorials-for-LLM` | `tutorials/extra_doc/LLM & VLM & Agent 面试问题总结.md` | `8583d1f8fee9e5cd7403faee9e58ee21f163b62c` | MIT |
| 专题讲义 DOC004 | `QiZishi/Autumn-Recruitment-Tutorials-for-LLM` | `tutorials/extra_doc/LLM & VLM & Agent 面试问题总结.md` | `8583d1f8fee9e5cd7403faee9e58ee21f163b62c` | MIT |

> 为避免歧义，逐题 `meta.yaml` 的 `source.repo` / `source.commit` / `source.path` / `source.license` / `source.url`
> 均按实际来源逐条记录，不以本表代替。

### 1.1 逐条来源字段

- **VLM001–VLM072**：`repo: km1994/AIGC-Interview-Book`，
  `path: 26_Multimodal/readme.md`，`license: GPL-3.0`，
  `commit: 34966dae0672c56ac6a4486dc32251b164decc8d`，
  `url: https://github.com/km1994/AIGC-Interview-Book/blob/main/26_Multimodal/readme.md`。
- **VLM073–VLM083**：`repo: QiZishi/Autumn-Recruitment-Tutorials-for-LLM`，
  `path: tutorials/extra_doc/LLM & VLM & Agent 面试问题总结.md`，`license: MIT`，
  `commit: 8583d1f8fee9e5cd7403faee9e58ee21f163b62c`，
  `url` 为对应的 GitHub blob 链接（路径含空格与中文，已做 URL 编码）。
- 每篇讲义 `meta.yaml` 的 `source` 同样记录 repo / path / license / commit / url。

## 2. 使用范围

1. **VLM 面试题（83 题）**：来源为 `km1994/AIGC-Interview-Book` 的 `26_Multimodal/readme.md`
   中 7 个板块下的 72 道 `###` 级问答，以及 `QiZishi/Autumn-Recruitment-Tutorials-for-LLM`
   的 `## §2 VLM 八股` 下 11 道 `### 2.x` 问答，合计 83 题。
2. **专题讲义（4 篇导入 + 1 篇原创）**：Haotian14 的算法手撕模板、CV 与多模态、LLM 基础三篇，以及 QiZishi
   的《LLM & VLM & Agent 面试问题总结》完整版（225KB，含 LLM/VLM/RLHF/Agent/RAG/评估）；
   另有 `DOC005`《14 天学习路线》为本项目原创内容（`category: 学习路线`），不属于上游导入内容，
   其 `meta.yaml` 的 `source.repo` 记为 `handcraft-llm-kernels`，不在本文件第三方许可证覆盖范围内。
3. **通用答疑（`library/qa/general.yaml`，16 条）**：由本项目根据 `README.md`、`SPEC.md`、
   `docs/LIBRARY_CONTRACT.md` 与 `engine/` 的实际行为撰写，**不是**上游仓库内容；
   它描述本仓库学习中心、四重门禁、SM-2、模拟考等真实机制。

## 3. 转换说明（保留原文为主，不做事实性改写）

### 3.1 VLM 题目

- 题号：km1994 的 72 题按文档出现顺序编号 `VLM001`–`VLM072`（跨 7 个板块连续编号）；
  QiZishi 的 11 题接着编号 `VLM073`–`VLM083`。
- 目录：`library/vlm/<NNN>_<ascii-slug>/`，含 `meta.yaml` + `answer.md`。
- `meta.yaml.title`：取源 `###` 标题，去掉开头的 `1.1 ` / `2.1 ` 等编号，保留问号与原有措辞。
- `meta.yaml.section` / `category`：按源 `##` 板块映射到契约 §3.3 的 8 个分类；
  QiZishi 部分统一使用 `综合面试`，`section` 为 `§2 VLM 八股`。
- `answer.md`：只放源 `###` 标题之后的答案正文，保留段落、列表、表格、代码块、LaTeX 与 HTML。
  仅做以下最小清理：
  - 去掉首尾空行、把连续 3 个以上空行压到最多 2 个；
  - QiZishi 原文以 `* 参考答案：` 引导：去除该标签行，并把整段续行统一缩进 4 格（保持嵌套列表层级），
    使其作为独立 Markdown 正常渲染；
  - 去掉题与题之间的 `---` 分隔线；
  - **未改写、未删减答案正文，未改动源文中的数字、术语或结论。**
- `meta.yaml` 中的 `difficulty`、`tags`、`key_points`、`follow_ups`、`related_items` 为本项目整理：
  - `key_points` 3~4 条，从对应源答案提炼；
  - `follow_ups` 每题 1~2 条（共 166 条），问题与答案由本项目撰写，内容忠实于源答案或由源答案
    直接延伸出的工程实践，不引用源答案没有的数字/事实；
  - `related_items` 关联本仓库 24 道手撕题（`T0-01`…`T4-04`），仅做学习路径跳转，不改变源答案。

### 3.2 专题讲义

- 目录与 `meta.yaml` 按契约 §4 生成；`order` 为 1–4（DOC005 为 5），`reading_min` 为按篇幅估算的阅读分钟数
  （文档按约 400~500 字/分钟估算，仅作学习规划参考）。
- `content.md` = 原文完整 markdown，仅在文件最前面加 2~3 行来源引用 blockquote；正文未改写、未删节。
- **DOC004** 保留 QiZishi 文档全文，包括其 `## §0 文档出处及内容说明`。该节说明本文档出处为
  Hello-Agents 项目（`https://github.com/datawhalechina/hello-agents`），原文档中的出处与原文链接
  均原样保留；本项目不删除、不改写该归属声明。
- **DOC005** 为 lead 维护的项目原创学习路线（`005_learning_path`），不属于第三方导入内容；
  它把 24 道手撕题、Hot 100、83 道 VLM 题与讲义排成 14 天计划，故 `order: 5`、无上游 commit/url。

### 3.3 许可证文件

本目录包含上游许可证全文（未修改）：

- `LICENSE-km1994-AIGC-Interview-Book-GPL-3.0.txt`（GNU GPL v3，674 行）
- `LICENSE-QiZishi-Autumn-Recruitment-Tutorials-for-LLM-MIT.txt`（MIT，Copyright (c) 2026 Zishi Qi）
- `LICENSE-Haotian14-Algorithm-Review-Handbook-MIT.txt`（MIT，Copyright (c) 2026 haotian14）

## 4. 许可证归属与分发声明（重要）

| 资产 | 许可证 | 版权/归属 |
|---|---|---|
| `library/vlm/VLM001`–`VLM072`（`answer.md`、`title` 等来自 km1994 的内容，及由答案派生整理的要点） | **GPL-3.0** | 上游 `km1994/AIGC-Interview-Book` 及其原作者 |
| `library/tutorials/DOC001`–`DOC003` | **MIT** | Copyright (c) 2026 haotian14 |
| `library/vlm/VLM073`–`VLM083`、`library/tutorials/DOC004` | **MIT** | Copyright (c) 2026 Zishi Qi；DOC004 §0 注明内容出处为 Hello-Agents 项目 |
| `library/tutorials/DOC005`（14 天学习路线） | **MIT**（本项目原创） | 本项目，非上游导入内容 |
| `meta.yaml` 中的 `follow_ups`、`key_points`、`related_items`、`tags` 等本项目整理字段 | 随对应题目来源许可证 | 本项目整理，基于上游答案；不改变上游内容的版权归属 |
| `library/qa/general.yaml`、本 `SOURCE.md`、`library/vlm/README.md` | 随本项目（MIT） | 本项目原创说明文字 |

特别提醒：

1. **GPL-3.0 部分**：来自 `km1994/AIGC-Interview-Book` 的 72 道题及其 `answer.md` 属于 GPL-3.0 覆盖的
   衍生内容。如将本仓库或 `library/vlm/` 对外分发，请遵守 GPL-3.0 的义务（保留版权与许可证声明、
   提供对应源码/衍生作品、不得附加额外限制等）。本项目根目录的 MIT 许可证仅覆盖本项目原创代码与文档，
   **不改变**上游内容各自的许可证。
2. **MIT 部分**：QiZishi 与 Haotian14 的讲义/问答按 MIT 分发，请保留版权声明与许可声明；
   文档 §0 中 Hello-Agents 的出处说明同样保留。
   补充提醒：QiZishi 仓库整体以 MIT 分发，但其文档 §0 注明内容出处为 Hello-Agents 项目
   （`https://github.com/datawhalechina/hello-agents`）；截至 2026-12-15 查询，该仓库在 GitHub 上的
   license 字段为 `NOASSERTION`（未声明标准 SPDX 许可证）。如对外公开再分发 DOC004，建议同时核对
   Hello-Agents 的许可与署名要求。
3. **文档内引用的第三方论文、数据集与模型**（如 CLIP、BLIP、LLaVA、Qwen-VL、InternVL、GLM-V、RefCOCO、
   Visual Genome、Shikra、GPT4-ROI 等）版权归各自权利人，本文档仅作学习引用与解读。
4. **仅限本地个人学习**：本项目及其题库不用于商业再分发；若需公开转载或商用，请先自行向对应上游作者
   确认许可与署名要求。本说明不构成法律意见。

## 5. 源内容已知问题与使用提醒

转换时忠实保留了源文表述，以下问题仅作提示，**未在 `answer.md` 中擅自改写**：

1. **Qwen-VL 系列名称**：km1994 的 6.2/6.3 等条目以「Qwen-VL」泛指 Qwen-VL 系列；其中 M-RoPE、
   窗口注意力、RMSNorm/SwiGLU 等特性更多对应 Qwen2-VL 及后续版本，源文未逐一区分版本号，
   引用时建议回到对应技术报告核对。
2. **LLaVA-1.5 连接器表述**：QiZishi 2.11 的范例中先写「ViT + 线性投影 + Vicuna」，后文又写
   「连接器（MLP）保持冻结」，源文自身表述略有出入；`answer.md` 原样保留，`meta.yaml` 的要点与追问
   未强化「线性投影」这一表述（LLaVA-1.5 的通用实现为两层 MLP 投影）。
3. **架构范式归类口径**：QiZishi 2.7 把 BLIP-2 与 Flamingo 同列为「基于跨模态注意力」范式；
   但 BLIP-2 实际是通过 Q-Former 产出视觉 query token 作为前缀交给冻结 LLM，常见分类也会把它归入
   「连接器/查询式」一路。这是源文的分类口径，`answer.md` 原样保留，回答时可按面试官语境说明两种归类方式。
4. **标题措辞**：km1994 的 1.4 标题「多模态的嵌入和传统词嵌入不是一回事？」等为源文原题，保留原问法。
5. **数字与结论**：答案中的规模数字（如 Whisper 68 万小时、Qwen-VL 14 亿图文对、CLIP 4 亿图文对、
   MAE 75% 遮蔽率、LLaVA 59 万/15 万数据量）均为源文表述，未在本项目中重新核验；用于面试答题时
   以对应论文为准。
6. **`follow_ups` 的性质**：每题 `follow_ups` 是本项目为学习中心自测而撰写的延伸问答，不是上游原文；
   它忠实于该题答案，但可能与上游最新版本或更细的论文细节存在差异，请以原文与论文为准。
7. **源文中的 HTML/LaTeX**：QiZishi 2.6 的 `<div align="center">`、`$$...$$` 公式以及 2.7 的
   含 `<br>` 表格均按源样保留，需由支持 HTML/LaTeX 的 Markdown 渲染器呈现。
8. **上游文档自述**：km1994 与 QiZishi 的答案属于面试复习整理，部分论断为作者个人经验总结
   （如「工程上一般」「主流做法」），并非严格综述；本项目未将其包装为学术结论。

## 6. 复现方式

1. 按上表 commit 克隆三个仓库到 `.tmp/repos/`（只读快照，不提交进仓库）。
2. 解析 `26_Multimodal/readme.md` 中 7 个 `##` 板块下的 `###` 问答；解析 QiZishi 文档
   `## §2 VLM 八股` 至 `## §3 RLHF 八股` 之间的 11 道 `### 2.x` 问答。
3. 按 §3.1 的清理规则写 `answer.md`，并合入本项目整理的 `meta.yaml` 字段。
4. 专题讲义 DOC001–DOC004 按 §3.2 原样拷贝并加来源 blockquote；DOC005 为项目原创学习路线；许可证按 §3.3 原样拷贝。
5. 校验项：83 个目录 × 2 文件、`answer.md` 均 ≥120 字符、`meta.yaml` 可被 `yaml.safe_load` 解析、
   `id` 与目录编号一致、72 道 km1994 + 11 道 QiZishi、4 篇导入讲义（+1 篇原创学习路线 DOC005）、
   `general.yaml` 16 条且可加载。
