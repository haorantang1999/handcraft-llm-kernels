import sys

def main():
    # 算法思路：斐波那契递推。dp[i] = dp[i-1] + dp[i-2]，
    # 最后一步要么走 1 级要么走 2 级。
    # 关键点：用 a、b 两个滚动变量代替整个 dp 数组，节省空间。
    # 易错点：n 较小时直接输出 n，避免多余计算。
    # 时间复杂度 O(n)，空间复杂度 O(1)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    if n <= 2:
        print(n)
        return
    a, b = 1, 2
    for _ in range(3, n + 1):
        a, b = b, a + b
    print(b)

if __name__ == "__main__":
    main()
