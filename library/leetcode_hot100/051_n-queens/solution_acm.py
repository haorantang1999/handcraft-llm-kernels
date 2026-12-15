import sys

def main():
    # 核心思路：回溯逐行放皇后，列与两条对角线用布尔数组标记占用。
    # 关键点：d1[r+c] 与 d2[r-c+n-1] 分别对应两条对角线方向。
    # 易错点：回溯要恢复现场；每行解按空格分隔输出。
    # 时间复杂度 O(n!)，空间复杂度 O(n)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    res = []
    board = [['.'] * n for _ in range(n)]
    cols = [False] * n
    d1 = [False] * (2 * n - 1)
    d2 = [False] * (2 * n - 1)

    def dfs(r):
        if r == n:
            res.append([''.join(row) for row in board])
            return
        for c in range(n):
            if cols[c] or d1[r + c] or d2[r - c + n - 1]:
                continue
            cols[c] = d1[r + c] = d2[r - c + n - 1] = True
            board[r][c] = 'Q'
            dfs(r + 1)
            board[r][c] = '.'
            cols[c] = d1[r + c] = d2[r - c + n - 1] = False

    dfs(0)
    for sol in res:
        print(' '.join(sol))

if __name__ == "__main__":
    main()
