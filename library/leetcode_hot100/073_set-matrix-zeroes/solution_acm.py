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
    # 核心思路：用第一行和第一列充当标记数组，实现 O(1) 额外空间。
    # 关键步骤：先单独记录第一行、第一列本身是否含 0；再用第一行第一列的
    # 标记把内部元素置零；最后根据记录单独处理第一行第一列，避免标记被覆盖。
    # 复杂度：时间 O(mn)，空间 O(1)。
    first_row = any(v == 0 for v in mat[0])
    first_col = any(mat[i][0] == 0 for i in range(m))
    for i in range(1, m):
        for j in range(1, n):
            if mat[i][j] == 0:
                mat[i][0] = 0
                mat[0][j] = 0
    for i in range(1, m):
        for j in range(1, n):
            if mat[i][0] == 0 or mat[0][j] == 0:
                mat[i][j] = 0
    if first_row:
        for j in range(n):
            mat[0][j] = 0
    if first_col:
        for i in range(m):
            mat[i][0] = 0
    for row in mat:
        print(' '.join(map(str, row)))

if __name__ == "__main__":
    main()
