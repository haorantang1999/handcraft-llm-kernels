# library/ · 学习题库与教学资产

本目录是「学习中心」(`/learn`) 的数据来源，包含三类导入资产 + 专题讲义 + 通用答疑。
所有内容均来自公开 GitHub 仓库，按原仓库许可证分发，**仅供本地个人学习使用**，版权归原作者所有。

## 目录

| 目录 | 内容 | 数量 | 来源 | 许可证 |
|---|---|---|---|---|
| `leetcode_hot100/` | LeetCode Hot 100 题目、题解、参考代码、测试用例 | 100 | [Hubert-hwk/hot100-judge](https://github.com/Hubert-hwk/hot100-judge) | MIT |
| `vlm/` | VLM 多模态面试 Q&A（含答题要点、追问） | 83 | [km1994/AIGC-Interview-Book](https://github.com/km1994/AIGC-Interview-Book)（72 题，GPL-3.0）+ [QiZishi/Autumn-Recruitment-Tutorials-for-LLM](https://github.com/QiZishi/Autumn-Recruitment-Tutorials-for-LLM)（11 题，MIT） | GPL-3.0 / MIT |
| `tutorials/` | 算法模板手册、CV 与多模态、LLM 基础、LLM/VLM/Agent 面试总结、14 天学习路线 | 5 | Haotian14/Algorithm-Review-Handbook（MIT）、QiZishi（MIT）、本项目原创（DOC005） | MIT |
| `qa/` | 通用答疑（学习中心用法、学习路线、判题机制、面试策略） | 16 | 本项目原创 | MIT |
| `sources/` | 来源说明 `SOURCE.md` 与许可证全文 | — | — | — |

另有 24 道手撕题的**教学讲义**位于 `problems/<id>_<slug>/lecture.md`（本项目原创，MIT），
学习中心会把它们与上述资产统一编目（`kernel` 分类）。

## 来源与版本

| 仓库 | commit | 抓取方式 |
|---|---|---|
| `Hubert-hwk/hot100-judge` | `038c0b5dd5c8198017ad2c1f1450f94317542d13` | 浅克隆 + 从 `public/data/*.json` 转换 |
| `km1994/AIGC-Interview-Book` | `34966dae0672c56ac6a4486dc32251b164decc8d` | 解析 `26_Multimodal/readme.md` |
| `QiZishi/Autumn-Recruitment-Tutorials-for-LLM` | `8583d1f8fee9e5cd7403faee9e58ee21f163b62c` | 解析 `tutorials/extra_doc/LLM & VLM & Agent 面试问题总结.md` 的 VLM 部分；拷贝全文为专题讲义 |
| `Haotian14/Algorithm-Review-Handbook` | `d96293cccfa40cf5bb3abf8f71bd6fbe94f2efcb` | 拷贝 `docs/08-coding-leetcode.md`、`06-cv-multimodal.md`、`04-llm.md` 为专题讲义 |

每个条目的 `meta.yaml` 都保留了 `source.repo / commit / path / license / url`；
许可证全文见 `sources/` 下对应目录。

## 重要声明

- **GPL-3.0 内容**：`vlm/` 中来自 `km1994/AIGC-Interview-Book` 的 72 道 Q&A 以及相关衍生整理
  （答题要点、追问）按 **GPL-3.0** 分发；许可证全文见 `sources/vlm/LICENSE-km1994-AIGC-Interview-Book-GPL-3.0.txt`。
  如再分发本目录，请遵守 GPL-3.0 的署名与相同方式共享要求。
- **MIT 内容**：Hot 100 数据/题解、QiZishi 与 Haotian14 的讲义、通用答疑为 MIT，
  许可证见 `sources/hot100/`、`sources/vlm/`。
- 本项目对导入内容做了结构化整理、补写答题要点/追问/精讲、增加本地练习运行器；
  这些增量部分同样按对应源内容的许可证分发。若原作者认为使用不当，请删除对应目录。
- 所有内容**不构成** LeetCode 官方题面；题面为社区整理版本，以原题链接为准。

## 重新生成

```bash
# Hot 100：从原始 JSON 快照重建 100 个题目目录（含运行器验证）
python tools/build_hot100_library.py
python tools/validate_hot100.py     # 期望 100/100 PASSED

# VLM / 讲义 / 通用答疑：内容与溯源已固化在 library/ 中（来源见 sources/vlm/SOURCE.md）
# 重新校验整个学习库（含 100 道 Hot 100 参考解实际运行）：
python tools/audit_learning.py
```

## 练习与判题说明

- Hot 100 的「练习」功能通过 `engine/leet_runner.py` 在**独立子进程**中运行候选代码，
  对照 `tests.json` 的 core 用例给出逐用例结果；不依赖 torch，不需要 GPU。
- 24 道手撕题仍使用 `engine/judge_runner.py` 的四重门禁（AST / 形状边界 / 数值梯度 / 性能），
  学习中心只展示答案与讲义，不替代四重门禁。
