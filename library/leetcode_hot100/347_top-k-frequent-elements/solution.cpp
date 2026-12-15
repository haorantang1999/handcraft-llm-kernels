class Solution {
public:
    // 算法思路: 哈希表统计频率, 按频率降序、数值升序排序后取前 k 个。
    // 关键点: 比较器先比频率再比数值, 保证输出顺序确定。
    // 时间复杂度 O(n log n), 空间复杂度 O(n)。
    vector<int> topKFrequent(vector<int>& nums, int k) {
        unordered_map<int, int> cnt;
        for (int x : nums) cnt[x]++;
        vector<pair<int, int>> items(cnt.begin(), cnt.end());
        // 按 (-频率, 数值) 排序，保证确定性顺序
        sort(items.begin(), items.end(), [](const pair<int, int>& a, const pair<int, int>& b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });
        vector<int> ans;
        for (int i = 0; i < k; i++) ans.push_back(items[i].first);
        return ans;
    }
};
