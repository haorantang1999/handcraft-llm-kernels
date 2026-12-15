import sys

def main():
    # ① 算法核心思路：矩阵每行、每列均递增，从右上角出发做 Z 字搜索，逐步排除一行或一列
    # ② 关键步骤与易错点：先读 m、n 再逐行读取矩阵，最后读 target；注意 r 递增与 c 递减的边界条件
    # ③ 时间复杂度 O(m + n)，空间复杂度 O(m * n)（存储矩阵）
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
    r, c = 0, n - 1
    found = False
    while r < m and c >= 0:
        if matrix[r][c] == target:
            found = True
            break
        elif matrix[r][c] > target:
            c -= 1
        else:
            r += 1
    print('true' if found else 'false')

if __name__ == '__main__':
    main()
