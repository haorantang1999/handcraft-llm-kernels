import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    # 核心思路：利用数组本身做原地哈希，把值 x（1<=x<=n）放到下标 x-1 处，
    # 使每个位置满足 nums[i] == i+1，从而可按下标判断缺失的最小正整数。
    # 关键步骤：交换用 while 循环反复进行，目标位置已就位或值越界时停止；
    # 最后扫描第一个 nums[i] != i+1 的位置即为答案，全部就位则答案是 n+1。
    # 复杂度：时间 O(n)，空间 O(1)。
    for i in range(n):
        while 1 <= nums[i] <= n and nums[nums[i] - 1] != nums[i]:
            idx = nums[i] - 1
            nums[i], nums[idx] = nums[idx], nums[i]
    for i in range(n):
        if nums[i] != i + 1:
            print(i + 1)
            return
    print(n + 1)

if __name__ == "__main__":
    main()
