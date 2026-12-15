def searchInsert(nums, target):
    # 核心思路：在升序数组中二分查找第一个 >= target 的位置，
    # 该位置就是插入下标，目标存在时也恰好是其下标。
    # 易错点：hi 初始为 len(nums)，采用左闭右开写法，循环条件 lo < hi。
    # 时间复杂度 O(log n)，空间复杂度 O(1)。
    # 二分查找第一个 >= target 的位置
    lo, hi = 0, len(nums)
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo
