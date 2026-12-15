import sys

def main():
    # 算法思路：动态规划。rob1 表示处理完当前家后的最大收益，
    # rob2 表示处理完上一家后的最大收益。
    # 关键点：每家的选择是偷或不偷，取 max(rob1, rob2 + v)，
    # 相邻两家不能同时偷；滚动变量节省空间。
    # 时间复杂度 O(n)，空间复杂度 O(1)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    rob2 = rob1 = 0
    for v in nums:
        rob2, rob1 = rob1, max(rob1, rob2 + v)
    print(rob1)

if __name__ == "__main__":
    main()
