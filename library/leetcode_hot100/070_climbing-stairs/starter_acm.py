import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    # TODO: 用 dp 递推（dp[i] = dp[i-1] + dp[i-2]）计算爬到第 n 阶的方法数并输出，末尾换行

if __name__ == "__main__":
    main()
