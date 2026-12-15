class Solution {
public:
    // 算法思路: 贪心。last 记录每个字母最后一次出现的下标, 扫描时扩展当前段右边界。
    // 关键点: i 到达 end 时切割一段, 记录长度后重置起点。
    // 时间复杂度 O(n), 空间复杂度 O(1) (字符集固定为 26)。
    vector<int> partitionLabels(string s) {
        int last[26] = {0};
        for (int i = 0; i < (int)s.size(); i++) last[s[i] - 'a'] = i;
        vector<int> ans;
        int start = 0, end = 0;
        for (int i = 0; i < (int)s.size(); i++) {
            end = max(end, last[s[i] - 'a']);
            if (i == end) {
                ans.push_back(end - start + 1);
                start = i + 1;
            }
        }
        return ans;
    }
};
