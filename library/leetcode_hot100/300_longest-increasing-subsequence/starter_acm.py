import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    # TODO: 计算最长严格递增子序列的长度并输出，末尾换行

if __name__ == "__main__":
    main()
