def searchMatrix(matrix, target):
    # ① 算法核心思路：矩阵按行、按列均递增，从右上角出发做 Z 字搜索，每次排除一整行或一整列
    # ② 关键步骤与易错点：先判空 matrix 和 matrix[0]；当前值大于 target 左移一列，小于 target 下移一行，相等即返回 True
    # ③ 时间复杂度 O(m + n)，空间复杂度 O(1)
    # 从右上角出发：大于 target 左移，小于 target 下移（Z 字搜索）
    if not matrix or not matrix[0]:
        return False
    m, n = len(matrix), len(matrix[0])
    r, c = 0, n - 1
    while r < m and c >= 0:
        if matrix[r][c] == target:
            return True
        elif matrix[r][c] > target:
            c -= 1
        else:
            r += 1
    return False
