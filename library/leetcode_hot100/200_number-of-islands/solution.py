def numIslands(grid):
    # 核心思路: 遍历网格，遇到陆地就计数并把整座岛屿淹没，避免重复统计。
    # 关键步骤: dfs 沿上下左右扩散，把访问过的陆地改为 0。
    # 易错点: 先判断越界再访问格子，防止下标越界。
    # 复杂度: 每个格子最多访问一次，时间 O(m·n)，空间 O(m·n) 最坏递归栈。
    if not grid or not grid[0]:
        return 0
    m, n = len(grid), len(grid[0])

    def dfs(i, j):
        # 越界或非陆地则返回，否则淹没该陆地
        if i < 0 or i >= m or j < 0 or j >= n or grid[i][j] != '1':
            return
        grid[i][j] = '0'
        dfs(i + 1, j)
        dfs(i - 1, j)
        dfs(i, j + 1)
        dfs(i, j - 1)

    cnt = 0
    for i in range(m):
        for j in range(n):
            if grid[i][j] == '1':
                cnt += 1
                dfs(i, j)
    return cnt
