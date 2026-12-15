import sys

def main():
    data = sys.stdin.read().split()
    if not data:
        return
    m = int(data[0])
    n = int(data[1])
    grid = []
    idx = 2
    for _ in range(m):
        grid.append(data[idx:idx + n])
        idx += n
    # TODO: BFS 计算全部腐烂所需分钟数并输出（无法全部腐烂输出 -1）

if __name__ == "__main__":
    main()
