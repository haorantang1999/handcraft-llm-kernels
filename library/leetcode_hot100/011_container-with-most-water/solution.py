def maxArea(height):
    # 核心思路：双指针从两端向中间收缩
    # 盛水量由较矮的一边决定，移动较矮指针才可能增大面积
    # 每次用当前面积更新答案后移动短板一侧
    # 时间复杂度 O(n)，空间复杂度 O(1)
    l, r = 0, len(height) - 1
    ans = 0
    while l < r:
        ans = max(ans, min(height[l], height[r]) * (r - l))
        if height[l] < height[r]:
            l += 1
        else:
            r -= 1
    return ans
