def largestRectangleArea(heights):
    # 算法思路: 单调栈。对每个柱子找左右第一个更矮的位置, 以它的高度为高的最大矩形
    # 宽度为 右边界下标减左边界下标再减一; 栈中存下标并保持高度递增。
    # 关键点: 末尾追加 0 作为哨兵, 保证循环结束后所有元素都被弹出计算。
    # 时间复杂度 O(n), 空间复杂度 O(n)。
    h = heights + [0]              # 末尾哨兵 0
    stack = [-1]
    ans = 0
    for i, v in enumerate(h):
        while stack[-1] != -1 and h[stack[-1]] > v:
            idx = stack.pop()
            ans = max(ans, h[idx] * (i - stack[-1] - 1))
        stack.append(i)
    return ans
