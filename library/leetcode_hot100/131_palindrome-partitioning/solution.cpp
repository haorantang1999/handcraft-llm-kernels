class Solution {
    // 核心思路：回溯 DFS，从 start 枚举回文片段 end 并递归处理下一段。
    // 关键点：isPal 双指针判回文；递归后 path 需 pop_back 恢复。
    // 易错点：分割到末尾时保存当前 path 的副本。
    // 时间复杂度 O(n * 2^n)，空间复杂度 O(n)。
public:
    vector<vector<string>> partition(string s) {
        int n = (int)s.size();
        vector<vector<string>> res;
        vector<string> path;
        function<bool(int, int)> isPal = [&](int i, int j) {
            while (i < j) {
                if (s[i] != s[j]) return false;
                i++;
                j--;
            }
            return true;
        };
        function<void(int)> dfs = [&](int start) {
            if (start == n) {
                res.push_back(path);
                return;
            }
            for (int end = start; end < n; end++) {
                if (isPal(start, end)) {
                    path.push_back(s.substr(start, end - start + 1));
                    dfs(end + 1);
                    path.pop_back();
                }
            }
        };
        dfs(0);
        return res;
    }
};
