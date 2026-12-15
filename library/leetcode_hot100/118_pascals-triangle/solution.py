def generate(numRows):
    # 算法思路：逐行构造杨辉三角。每行两端固定为 1，
    # 中间元素等于上一行相邻两数之和。
    # 关键点：行 r 有 r+1 个元素，先整行初始化为 1 再只更新中间部分，
    # 易错点是边界下标，中间元素从 1 到 r-1 遍历。
    # 时间复杂度 O(numRows^2)，空间复杂度 O(numRows^2)。
    res = []
    for r in range(numRows):
        row = [1] * (r + 1)
        for i in range(1, r):
            row[i] = res[r - 1][i - 1] + res[r - 1][i]
        res.append(row)
    return res
