import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    m = int(data[0])
    n = int(data[1])
    matrix = []
    idx = 2
    for _ in range(m):
        matrix.append(list(map(int, data[idx:idx + n])))
        idx += n
    target = int(data[idx])
    # TODO: 在有序矩阵中搜索 target，输出 true 或 false

if __name__ == '__main__':
    main()
