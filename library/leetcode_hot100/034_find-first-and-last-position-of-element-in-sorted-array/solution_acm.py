import sys

def main():
    # 核心思路：两次二分分别求下界与上界，答案区间为 [下界, 上界-1]。
    # 易错点：下界越界或元素不匹配时输出 -1 -1。
    # 时间复杂度 O(log n)，空间复杂度 O(1)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    target = int(data[1 + n])

    def lower():
        lo, hi = 0, len(nums)
        while lo < hi:
            mid = (lo + hi) // 2
            if nums[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def upper():
        lo, hi = 0, len(nums)
        while lo < hi:
            mid = (lo + hi) // 2
            if nums[mid] <= target:
                lo = mid + 1
            else:
                hi = mid
        return lo

    l = lower()
    if l == len(nums) or nums[l] != target:
        print('-1 -1')
    else:
        print(l, upper() - 1)

if __name__ == "__main__":
    main()
