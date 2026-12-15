import sys

def main():
    # 核心思路：读入旋转数组与目标值，利用二分中必有一半有序的特点缩小范围。
    # 易错点：注意区间端点比较的开闭关系，找不到时输出 -1。
    # 时间复杂度 O(log n)，空间复杂度 O(1)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    target = int(data[1 + n])
    lo, hi = 0, n - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            print(mid)
            return
        if nums[lo] <= nums[mid]:
            if nums[lo] <= target < nums[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        else:
            if nums[mid] < target <= nums[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
    print(-1)

if __name__ == "__main__":
    main()
