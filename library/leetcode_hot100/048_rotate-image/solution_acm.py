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
    # 核心思路：先沿主对角线转置，再逐行反转，两步合成顺时针旋转 90 度。
    # 关键步骤：转置时内层循环从 i+1 开始，避免对角元素被重复交换；
    # 反转必须对每一行整体进行，两步顺序不能颠倒。
    # 复杂度：时间 O(n^2)，空间 O(1)。
    for i in range(n):
        for j in range(i + 1, n):
            mat[i][j], mat[j][i] = mat[j][i], mat[i][j]
    for row in mat:
        row.reverse()
    for row in mat:
        print(' '.join(map(str, row)))

if __name__ == "__main__":
    main()
