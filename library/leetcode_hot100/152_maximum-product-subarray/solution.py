def maxProduct(nums):
    # 算法思路：动态规划。同时维护以当前元素结尾的最大乘积 cur_max 与
    # 最小乘积 cur_min，因为负数会把大小关系反转（负负得正）。
    # 关键点：遇到负数时先交换 cur_max 与 cur_min，再分别更新；
    # 每个元素都可能单独作为新子数组起点，所以与 v 本身比较取最值。
    # 时间复杂度 O(n)，空间复杂度 O(1)。
    cur_max = cur_min = best = nums[0]
    for v in nums[1:]:
        if v < 0:
            cur_max, cur_min = cur_min, cur_max
        cur_max = max(v, cur_max * v)
        cur_min = min(v, cur_min * v)
        best = max(best, cur_max)
    return best
