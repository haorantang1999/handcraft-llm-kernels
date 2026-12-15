# 207. 课程表

> 难度：Medium · 专题：图论 · Hot 100 出现频率：#99 · [LeetCode 原题](https://leetcode.cn/problems/course-schedule/)

## 题目描述

你这个学期必须选修 numCourses 门课程，记为 0 到 numCourses-1。在选修某些课程之前需要一些先修课程，先修课程用数组 prerequisites 表示，其中 prerequisites[i] = [a, b] 表示要学习课程 a 必须先学习课程 b。请你判断是否可能完成所有课程的学习，即课程安排是否存在合法的拓扑排序。

## 示例

### 示例 1

```text
输入：numCourses=2, prerequisites=[[1, 0]]
输出：true
```

### 示例 2

```text
输入：numCourses=2, prerequisites=[[1, 0], [0, 1]]
输出：false
```

### 示例 3

```text
输入：numCourses=4, prerequisites=[[1, 0], [2, 0], [3, 1], [3, 2]]
输出：true
```

## 输入输出契约

- 核心代码模式：`def canFinish(numCourses: int, prerequisites: List[List[int]]) -> bool`

- 参数含义：

  | 参数 | 类型 | 说明 |
  |---|---|---|
  | `numCourses` | `int` | 课程数量 |
  | `prerequisites` | `int[][]` | 先修关系，每项为 [a, b] 表示先学 b 再学 a |

- 返回值/原地修改：返回 `bool`：能否完成所有课程。

### ACM 模式

```text
输入：
第一行两个整数 n 和 m，n 表示课程数，m 表示先修关系的数量。
接下来 m 行，每行两个整数 a 和 b，表示学习课程 a 之前必须先学习课程 b。
输出：
输出 true 或 false，表示能否完成所有课程的学习，末尾换行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
