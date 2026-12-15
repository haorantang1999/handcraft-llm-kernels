import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    mat = []
    idx = 1
    for _ in range(n):
        mat.append(list(map(int, data[idx:idx + n])))
        idx += n
    # TODO: 原地顺时针旋转 90 度并逐行输出（每行空格分隔，末尾换行）

if __name__ == "__main__":
    main()
