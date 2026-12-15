# 295. 数据流的中位数

> 难度：Hard · 专题：堆 · Hot 100 出现频率：#158 · [LeetCode 原题](https://leetcode.cn/problems/find-median-from-data-stream/)

## 题目描述

设计一个支持两种操作的数据结构：addNum(int val) 将一个整数加入数据流；findMedian() 返回当前所有元素的中位数，若元素个数为偶数则返回中间两个数的平均值。

## 示例

### 示例 1

```text
输入：
["MedianFinder", "addNum", "addNum", "findMedian", "addNum", "findMedian", "addNum", "findMedian"]
[[], [1], [2], [], [3], [], [4], []]
输出：
[null, null, null, 1.5, null, 2, null, 2.5]
```

### 示例 2

```text
输入：
["MedianFinder", "addNum", "addNum", "addNum", "findMedian"]
[[], [5], [5], [5], []]
输出：
[null, null, null, null, 5]
```

## 输入输出契约

- 核心代码模式：实现设计类 `MedianFinder`（ops 题型，按操作序列驱动）。
- 参数与返回：

  | 操作 | 参数 | 返回值 |
  |---|---|---|
  | `MedianFinder(...)`（构造） | 无 | `null`（构造记为空） |
  | `addNum(...)` | `arg0`（int） | `void` |
  | `findMedian(...)` | 无 | `double` |

- 返回值/驱动方式：每个用例依次执行构造与各方法调用，`void` 方法在结果数组中记为 `null`；浮点返回值按 `1e-5` 相对容差比较。

### ACM 模式

```text
输入：
第一行一个整数 m，表示操作次数。
接下来 m 行，每行一个操作：addNum 后跟一个整数 x 表示插入数据；findMedian 无参数表示查询中位数。
输出：
按操作顺序输出每个 findMedian 的结果，每个一行。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
