import sys

def main():
    # 算法思路：逐行输出杨辉三角，每行两端为 1，
    # 中间元素由上一行相邻两数之和得到。
    # 关键点：按题目要求每行数字以单个空格分隔，行与行之间换行。
    # 易错点：下一行长度比当前行多 1，两端保持为 1。
    # 时间复杂度 O(numRows^2)，空间复杂度 O(numRows)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    num_rows = int(data[0])
    row = [1]
    for _ in range(num_rows):
        print(' '.join(map(str, row)))
        nxt = [1] * (len(row) + 1)
        for i in range(1, len(row)):
            nxt[i] = row[i - 1] + row[i]
        row = nxt

if __name__ == "__main__":
    main()
