def subsets(nums):
    # 核心思路: 回溯枚举子集，进入每层先把当前 path 记为一个子集。
    # 关键步骤: start 限制只能向后取元素，避免产生重复子集。
    # 易错点: 要在扩展前记录当前路径，否则会漏掉空集等中间结果。
    # 复杂度: 子集共 2^n 个，时间 O(n·2^n)，空间 O(n)。
    res = []
    n = len(nums)

    def dfs(start, path):
        res.append(path[:])
        for i in range(start, n):   # 按起始下标递增扩展，保证确定性顺序
            path.append(nums[i])
            dfs(i + 1, path)
            path.pop()

    dfs(0, [])
    return res
