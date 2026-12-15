def dailyTemperatures(temperatures):
    # 算法思路: 单调栈。从右向左遍历, 栈存下标且温度严格递减, 栈顶即右侧第一个更高温度。
    # 关键点: 弹出所有温度不大于当前值的下标; 答案为栈顶下标与当前下标之差。
    # 时间复杂度 O(n), 空间复杂度 O(n)。
    n = len(temperatures)
    ans = [0] * n
    stack = []                     # 单调递减栈，存下标
    for i in range(n - 1, -1, -1):
        while stack and temperatures[stack[-1]] <= temperatures[i]:
            stack.pop()
        if stack:
            ans[i] = stack[-1] - i
        stack.append(i)
    return ans
