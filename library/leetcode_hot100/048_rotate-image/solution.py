def rotate(matrix):
    # 核心思路：先沿主对角线转置，再逐行反转，两步合成顺时针旋转 90 度。
    # 关键步骤：转置时内层循环从 i+1 开始，避免对角元素被重复交换；
    # 反转必须对每一行整体进行，两步顺序不能颠倒。
    # 复杂度：时间 O(n^2)，空间 O(1)。
    n = len(matrix)
    for i in range(n):
        for j in range(i + 1, n):
            matrix[i][j], matrix[j][i] = matrix[j][i], matrix[i][j]
    for row in matrix:
        row.reverse()
