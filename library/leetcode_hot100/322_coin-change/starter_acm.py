import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    amount = int(data[1])
    coins = list(map(int, data[2:2 + n]))
    # TODO: 用完全背包 DP 求最少硬币数并输出（无法凑成输出 -1），末尾换行

if __name__ == "__main__":
    main()
