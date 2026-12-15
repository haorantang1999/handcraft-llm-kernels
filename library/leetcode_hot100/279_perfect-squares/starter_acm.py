import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    # TODO: 用 dp[i] = min(dp[i - j*j] + 1) 计算最少完全平方数个数并输出，末尾换行

if __name__ == "__main__":
    main()
