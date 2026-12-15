class Solution {
public:
    vector<vector<int>> merge(vector<vector<int>>& intervals) {
        // 核心思路：先按左端点排序，使可能重叠的区间必然相邻，再线性扫描合并。
        // 关键步骤：当前区间左端点不超过结果末尾区间的右端点时合并，并把右端点
        // 更新为两者较大值；否则作为新区间直接加入结果。
        // 复杂度：时间 O(n log n)（排序主导），空间 O(n)。
        sort(intervals.begin(), intervals.end());
        vector<vector<int>> res;
        for (auto& p : intervals) {
            if (!res.empty() && p[0] <= res.back()[1])
                res.back()[1] = max(res.back()[1], p[1]);
            else
                res.push_back(p);
        }
        return res;
    }
};
