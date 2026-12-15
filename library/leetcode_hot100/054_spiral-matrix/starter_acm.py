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
    # TODO: 按顺时针螺旋顺序输出所有元素（空格分隔，末尾换行）

if __name__ == "__main__":
    main()
