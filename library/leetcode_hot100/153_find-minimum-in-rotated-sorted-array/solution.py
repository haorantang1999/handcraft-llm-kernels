def findMin(nums):
    # 核心思路：与右端点 nums[hi] 比较进行二分，定位旋转数组的最小值。
    # 关键点：nums[mid] > nums[hi] 说明最小值在右半边，否则在左半边含 mid。
    # 易错点：循环条件用 lo < hi，结束时 nums[lo] 即最小值。
    # 时间复杂度 O(log n)，空间复杂度 O(1)。
    # 二分：与右端点比较判断最小值在左半边还是右半边
    lo, hi = 0, len(nums) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] > nums[hi]:
            lo = mid + 1
        else:
            hi = mid
    return nums[lo]
