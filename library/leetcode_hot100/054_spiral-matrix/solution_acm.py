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
    # 核心思路：用半开区间 [left,right) x [top,bottom) 表示尚未遍历的区域，
    # 按上、右、下、左四条边逐圈读取元素并逐步收缩边界。
    # 关键步骤：每圈走完上、右两边后检查区域是否仍有效再走下面两边，
    # 否则单行或单列场景会重复读取元素。
    # 复杂度：时间 O(mn)，空间 O(1)（不计返回数组）。
    left, right = 0, n
    top, bottom = 0, m
    res = []
    while left < right and top < bottom:
        for i in range(left, right):
            res.append(mat[top][i])
        top += 1
        for i in range(top, bottom):
            res.append(mat[i][right - 1])
        right -= 1
        if not (left < right and top < bottom):
            break
        for i in range(right - 1, left - 1, -1):
            res.append(mat[bottom - 1][i])
        bottom -= 1
        for i in range(bottom - 1, top - 1, -1):
            res.append(mat[i][left])
        left += 1
    print(' '.join(map(str, res)))

if __name__ == "__main__":
    main()
