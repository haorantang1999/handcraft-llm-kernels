def trap(height):
    # 核心思路：每个位置的存水量由左右两侧最高柱的较小者决定
    # 双指针从两端向中间推进，同时维护两侧当前最大值
    # 哪侧最大值较小就结算哪侧，累加 lmax - height[l]
    # 时间复杂度 O(n)，空间复杂度 O(1)
    n = len(height)
    l, r = 0, n - 1
    lmax = rmax = 0
    ans = 0
    while l <= r:
        if lmax <= rmax:
            lmax = max(lmax, height[l])
            ans += lmax - height[l]
            l += 1
        else:
            rmax = max(rmax, height[r])
            ans += rmax - height[r]
            r -= 1
    return ans
