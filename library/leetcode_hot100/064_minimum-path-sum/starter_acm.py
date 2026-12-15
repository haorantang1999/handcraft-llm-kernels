import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    m = int(data[0])
    n = int(data[1])
    grid = []
    idx = 2
    for _ in range(m):
        grid.append(list(map(int, data[idx:idx + n])))
        idx += n
    # TODO: 动态规划求最小路径和并输出

if __name__ == "__main__":
    main()
