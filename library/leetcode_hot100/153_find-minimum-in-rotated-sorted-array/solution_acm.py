import sys

def main():
    # 核心思路：二分与右端点比较，不断缩小区间找到最小值。
    # 易错点：循环条件 lo < hi，结束时 lo 指向最小值下标。
    # 时间复杂度 O(log n)，空间复杂度 O(1)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    lo, hi = 0, n - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] > nums[hi]:
            lo = mid + 1
        else:
            hi = mid
    print(nums[lo])

if __name__ == "__main__":
    main()
