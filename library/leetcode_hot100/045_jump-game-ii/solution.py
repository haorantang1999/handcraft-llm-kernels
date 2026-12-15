def jump(nums):
    # 算法思路: 贪心。维护当前这一跳的边界 cur_end, 以及遍历中可达的最远位置 farthest。
    # 关键点: 只遍历到倒数第二格; 当 i 到达 cur_end 时跳数加一, 并将边界更新为 farthest。
    # 时间复杂度 O(n), 空间复杂度 O(1)。
    n = len(nums)
    if n <= 1:
        return 0
    jumps = 0
    cur_end = 0
    farthest = 0
    for i in range(n - 1):
        farthest = max(farthest, i + nums[i])
        if i == cur_end:
            jumps += 1
            cur_end = farthest
    return jumps
