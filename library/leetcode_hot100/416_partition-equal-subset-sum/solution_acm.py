import sys

def main():
    # 算法思路：等价于 0/1 背包。若能选出若干数凑成总和的一半 target，
    # 则剩余数自然构成另一半，即可等和分割。
    # 关键点：总和为奇数直接输出 false；内层循环从大到小遍历保证每个数只用一次。
    # 易错点：空数组总和为 0 时按 LeetCode 语义应输出 true。
    # 时间复杂度 O(n * target)，空间复杂度 O(target)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    total = sum(nums)
    if total % 2 == 1:
        print('false')
        return
    target = total // 2
    dp = [False] * (target + 1)
    dp[0] = True
    for v in nums:
        for s in range(target, v - 1, -1):
            if dp[s - v]:
                dp[s] = True
    print('true' if dp[target] else 'false')

if __name__ == "__main__":
    main()
