# 155. 最小栈

> 难度：Medium · 专题：栈 · Hot 100 出现频率：#64 · [LeetCode 原题](https://leetcode.cn/problems/min-stack/)

## 题目描述

设计一个支持 push、pop、top 操作，并能在常数时间内检索到最小元素的栈。push(x) 将元素 x 推入栈中，pop() 删除栈顶元素，top() 获取栈顶元素，getMin() 检索栈中的最小元素。各方法的时间复杂度都应为 O(1)。

## 示例

### 示例 1

```text
输入：
["MinStack", "push", "push", "push", "getMin", "pop", "top", "getMin"]
[[], [-2], [0], [-3], [], [], [], []]
输出：
[null, null, null, null, -3, null, 0, -2]
```

### 示例 2

```text
输入：
["MinStack", "push", "push", "getMin", "getMin"]
[[], [5], [3], [], []]
输出：
[null, null, null, 3, 3]
```

## 输入输出契约

- 核心代码模式：实现设计类 `MinStack`（ops 题型，按操作序列驱动）。
- 参数与返回：

  | 操作 | 参数 | 返回值 |
  |---|---|---|
  | `MinStack(...)`（构造） | 无 | `null`（构造记为空） |
  | `push(...)` | `arg0`（int） | `void` |
  | `pop(...)` | 无 | `void` |
  | `top(...)` | 无 | `int` |
  | `getMin(...)` | 无 | `int` |

- 返回值/驱动方式：每个用例依次执行构造与各方法调用，`void` 方法在结果数组中记为 `null`；浮点返回值按 `1e-5` 相对容差比较。

### ACM 模式

```text
输入：
第一行一个整数 m，表示操作次数。
接下来 m 行，每行一个操作，格式为：push x（入栈）、pop（出栈）、top（取栈顶）、getMin（取最小值）。
输出：
按顺序输出每次 top 与 getMin 操作的结果，每个一行，末尾换行；若没有这类操作则无输出。
```

- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。

## 数据范围

- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。
