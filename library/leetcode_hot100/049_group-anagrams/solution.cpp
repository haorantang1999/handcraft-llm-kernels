class Solution {
public:
    vector<vector<string>> groupAnagrams(vector<string>& strs) {
        // 核心思路：把每个字符串排序得到统一键，哈希表按键分组
        // 键首次出现时新建分组并记录组下标
        // 时间复杂度 O(n * k log k)，空间复杂度 O(n * k)
        unordered_map<string, int> idx;
        vector<vector<string>> groups;
        for (const string& s : strs) {
            string key = s;
            sort(key.begin(), key.end());
            if (!idx.count(key)) {
                idx[key] = (int)groups.size();
                groups.push_back({});
            }
            groups[idx[key]].push_back(s);
        }
        return groups;
    }
};
