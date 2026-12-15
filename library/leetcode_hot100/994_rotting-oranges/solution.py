from collections import deque


def orangesRotting(grid):
    # 核心思路: 多源 BFS，所有烂橘子同时向外扩散，扩散层数即所需分钟数。
    # 关键步骤: 初始把全部烂橘子入队并统计新鲜橘子数，逐层感染并计时。
    # 易错点: 结束时仍有新鲜橘子说明无法全部感染，返回 -1。
    # 复杂度: 每个格子入队一次，时间 O(m·n)，空间 O(m·n)。
    m, n = len(grid), len(grid[0])
    q = deque()
    fresh = 0
    for i in range(m):
        for j in range(n):
            if grid[i][j] == '2':
                q.append((i, j))
            elif grid[i][j] == '1':
                fresh += 1
    minutes = 0
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    # 多源 BFS，按层扩散，一层代表一分钟
    while q and fresh > 0:
        for _ in range(len(q)):
            i, j = q.popleft()
            for di, dj in dirs:
                ni, nj = i + di, j + dj
                if 0 <= ni < m and 0 <= nj < n and grid[ni][nj] == '1':
                    grid[ni][nj] = '2'
                    fresh -= 1
                    q.append((ni, nj))
        minutes += 1
    return -1 if fresh > 0 else minutes
