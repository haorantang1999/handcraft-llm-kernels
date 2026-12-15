import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    m = int(data[0])
    n = int(data[1])
    # TODO: 动态规划计算不同路径数并输出

if __name__ == "__main__":
    main()
