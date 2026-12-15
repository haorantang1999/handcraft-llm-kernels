# 146. LRU 缓存

> 难度：Medium · 专题：链表 · Hot 100 出现频率：#2 · [LeetCode 原题](https://leetcode.cn/problems/lru-cache/)

## 题目描述

请你设计并实现一个满足 LRU（最近最少使用）缓存约束的数据结构。get(key) 返回关键字的值，若不存在返回 -1；put(key, value) 写入或更新关键字的值，当缓存容量达到上限时，应淘汰最久未使用的关键字。get 和 put 的平均时间复杂度应为 O(1)。

## 示例

### 示例 1

```text
输入：
["LRUCache", "put", "put", "get", "put", "get", "put", "get", "get", "get"]
[[2], [1, 1], [2, 2], [1], [3, 3], [2], [4, 4], [1], [3], [4]]
输出：
[null, null, null, 1, null, -1, null, -1, 3, 4]
```

### 示例 2

```text
输入：
["LRUCache", "put", "get", "put", "get", "get"]
[[1], [1, 1], [1], [2, 2], [1], [2]]
输出：
[null, null, 1, null, -1, 2]
```

## 输入输出契约

- 核心代码模式：实现设计类 `LRUCache`（ops 题型，按操作序列驱动）。
- 参数与返回：

  | 操作 | 参数 | 返回值 |
  |---|---|---|
  | `LRUCache(...)`（构造） | `capacity`（int） | `null`（构造记为空） |
  | `put(...)` | `arg0`（int）、`arg1`（int） | `void` |
  | `get(...)` | `arg0`（int） | `int` |

- 返回值/驱动方式：每个用例依次执行构造与各方法调用，`void` 方法在结果数组中记为 `null`；浮点返回值按 `1e-5` 相对容差比较。

### ACM 模式

```text
输入：
第一行两个整数 capacity 和 m，表示缓存容量与操作次数。
接下来 m 行，每行一个操作：put 后跟两个整数（put key value），get 后跟一个整数（get key）。
输出：
按顺序输出所有 get 操作的返回值，每个一行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
