def solveNQueens(n):
    # 核心思路：回溯逐行放置皇后，用三个布尔数组标记列、主对角线和副对角线。
    # 关键点：主对角线用 r+c 唯一标识，副对角线用 r-c+n-1 唯一标识。
    # 易错点：递归返回后必须撤销标记并还原棋盘；到达末行时保存棋盘副本。
    # 时间复杂度 O(n!)，空间复杂度 O(n)。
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
    return res
