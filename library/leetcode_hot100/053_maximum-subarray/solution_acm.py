import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    # 核心思路：Kadane 算法，cur 记录以当前位置结尾的最大子数组和，
    # 每个元素要么单独成段，要么接在前一个最优段之后，二者取较大值。
    # 关键步骤：best 持续更新为全局最大值；全为负数时 cur 也能正确
    # 从最大元素重新开始，因此无需特判。
    # 复杂度：时间 O(n)，空间 O(1)。
    cur = best = nums[0]
    for v in nums[1:]:
        cur = max(v, cur + v)
        best = max(best, cur)
    print(best)

if __name__ == "__main__":
    main()
