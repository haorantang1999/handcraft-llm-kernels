import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    m = int(data[0])
    n = int(data[1])
    mat = []
    idx = 2
    for _ in range(m):
        mat.append(list(map(int, data[idx:idx + n])))
        idx += n
    # TODO: 原地将含 0 的行列全部置零，并逐行输出（每行空格分隔，末尾换行）

if __name__ == "__main__":
    main()
