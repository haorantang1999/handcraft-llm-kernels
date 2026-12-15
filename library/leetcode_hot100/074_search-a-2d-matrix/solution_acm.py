import sys

def main():
    # 核心思路：把矩阵视作一维有序数组做二分，mid 还原为行与列。
    # 易错点：读入矩阵后注意 target 的解析位置；命中输出 true。
    # 时间复杂度 O(log(m*n))，空间复杂度 O(1)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    m = int(data[0]); n = int(data[1])
    matrix = []
    idx = 2
    for _ in range(m):
        matrix.append(list(map(int, data[idx:idx + n])))
        idx += n
    target = int(data[idx])
    lo, hi = 0, m * n - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        v = matrix[mid // n][mid % n]
        if v == target:
            print('true')
            return
        elif v < target:
            lo = mid + 1
        else:
            hi = mid - 1
    print('false')

if __name__ == "__main__":
    main()
