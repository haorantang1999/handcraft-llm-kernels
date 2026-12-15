class Solution {
public:
    vector<vector<int>> subsets(vector<int>& nums) {
        // 核心思路: 回溯枚举子集，进入每层先把当前 path 记为一个子集。
        // 关键步骤: start 限制只能向后取元素，避免产生重复子集。
        // 易错点: 要在扩展前记录当前路径，否则会漏掉空集等中间结果。
        // 复杂度: 子集共 2^n 个，时间 O(n·2^n)，空间 O(n)。
        vector<vector<int>> res;
        int n = nums.size();
        vector<int> path;
        function<void(int)> dfs = [&](int start) {
            res.push_back(path);
            for (int i = start; i < n; i++) {  // 按起始下标递增扩展，保证确定性顺序
                path.push_back(nums[i]);
                dfs(i + 1);
                path.pop_back();
            }
        };
        dfs(0);
        return res;
    }
};
