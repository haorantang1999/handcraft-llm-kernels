import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    # TODO: 用滚动 DP 计算不相邻偷窃的最大金额并输出，末尾换行

if __name__ == "__main__":
    main()
