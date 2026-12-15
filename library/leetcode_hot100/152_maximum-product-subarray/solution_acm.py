import sys

def main():
    # 算法思路：动态规划。同时维护以当前元素结尾的最大乘积 cur_max 与
    # 最小乘积 cur_min，负数会反转大小关系（负负得正）。
    # 关键点：遇到负数先交换两个状态再更新；每个元素可单独成子数组。
    # 易错点：数组可能全为负数，不能只保留最大乘积。
    # 时间复杂度 O(n)，空间复杂度 O(1)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    cur_max = cur_min = best = nums[0]
    for v in nums[1:]:
        if v < 0:
            cur_max, cur_min = cur_min, cur_max
        cur_max = max(v, cur_max * v)
        cur_min = min(v, cur_min * v)
        best = max(best, cur_max)
    print(best)

if __name__ == "__main__":
    main()
