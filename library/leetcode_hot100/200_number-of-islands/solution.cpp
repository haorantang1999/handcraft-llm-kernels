class Solution {
public:
    int numIslands(vector<vector<char>>& grid) {
        // 核心思路: 遍历网格，遇到陆地就计数并把整座岛屿淹没，避免重复统计。
        // 关键步骤: dfs 沿上下左右扩散，把访问过的陆地改为 0。
        // 易错点: 先判断越界再访问格子，防止下标越界。
        // 复杂度: 每个格子最多访问一次，时间 O(m·n)，空间 O(m·n) 最坏递归栈。
        if (grid.empty() || grid[0].empty()) return 0;
        int m = grid.size(), n = grid[0].size(), cnt = 0;
        function<void(int, int)> dfs = [&](int i, int j) {
            if (i < 0 || i >= m || j < 0 || j >= n || grid[i][j] != '1') return;
            grid[i][j] = '0';
            dfs(i + 1, j); dfs(i - 1, j); dfs(i, j + 1); dfs(i, j - 1);
        };
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (grid[i][j] == '1') { cnt++; dfs(i, j); }
        return cnt;
    }
};
