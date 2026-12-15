import sys

def main():
    # 核心思路：二分查找第一个 >= target 的位置并输出该下标。
    # 易错点：hi 初始为 n，左闭右开区间，循环条件 lo < hi。
    # 时间复杂度 O(log n)，空间复杂度 O(1)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    target = int(data[1 + n])
    lo, hi = 0, len(nums)
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    print(lo)

if __name__ == "__main__":
    main()
