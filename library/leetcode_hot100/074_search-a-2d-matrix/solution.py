def searchMatrix(matrix, target):
    # 核心思路：矩阵按行递增且行首大于上一行行尾，等价于一个一维有序数组，
    # 对一维下标 mid 直接二分，再还原为行列坐标取值。
    # 易错点：行列转换用 mid // n 与 mid % n。
    # 时间复杂度 O(log(m*n))，空间复杂度 O(1)。
    # 把 m×n 矩阵拉平成一维升序数组做二分
    m, n = len(matrix), len(matrix[0])
    lo, hi = 0, m * n - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        v = matrix[mid // n][mid % n]
        if v == target:
            return True
        elif v < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return False
