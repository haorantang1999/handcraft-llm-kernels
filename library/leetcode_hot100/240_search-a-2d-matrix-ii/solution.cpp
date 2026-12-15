class Solution {
public:
    bool searchMatrix(vector<vector<int>>& matrix, int target) {
        // ① 算法核心思路：矩阵按行、按列均递增，从右上角出发做 Z 字搜索，每次排除一整行或一整列
        // ② 关键步骤与易错点：先判空 matrix 与 matrix[0]；当前值大于 target 左移一列，小于 target 下移一行
        // ③ 时间复杂度 O(m + n)，空间复杂度 O(1)
        // 从右上角出发：大于 target 左移，小于 target 下移（Z 字搜索）
        if (matrix.empty() || matrix[0].empty()) return false;
        int m = (int)matrix.size(), n = (int)matrix[0].size();
        int r = 0, c = n - 1;
        while (r < m && c >= 0) {
            if (matrix[r][c] == target) return true;
            if (matrix[r][c] > target) c--;
            else r++;
        }
        return false;
    }
};
