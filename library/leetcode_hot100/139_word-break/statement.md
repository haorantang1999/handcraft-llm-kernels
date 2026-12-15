# 139. 单词拆分

> 难度：Medium · 专题：动态规划 · Hot 100 出现频率：#94 · [LeetCode 原题](https://leetcode.cn/problems/word-break/)

## 题目描述

给你一个字符串 s 和一个字符串列表 wordDict 作为字典。请判断是否可以利用字典中出现的单词拼接出 s。不要求字典中的单词全部使用，且单词可以重复使用。

## 示例

### 示例 1

```text
输入：s="leetcode", wordDict=["leet", "code"]
输出：true
```

### 示例 2

```text
输入：s="applepenapple", wordDict=["apple", "pen"]
输出：true
```

### 示例 3

```text
输入：s="catsandog", wordDict=["cats", "dog", "sand", "and", "cat"]
输出：false
```

## 输入输出契约

- 核心代码模式：`def wordBreak(s: str, wordDict: List[str]) -> bool`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `s` | `string` | 待拆分的字符串 |
  | `wordDict` | `string[]` | 字典单词列表 |

- 返回值/原地修改：返回 `bool`：s 能否由字典中的单词拼接而成。

### ACM 模式

```text
输入：
第一行一个字符串 s（仅含小写字母）。
第二行一个整数 m，表示字典中单词的个数。
第三行 m 个单词，空格分隔。
输出：
输出 true 或 false，表示 s 能否由字典中的单词拼接而成，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
