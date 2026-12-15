class Solution {
public:
    vector<int> twoSum(vector<int>& nums, int target) {
        // 核心思路：哈希表 m 记录每个值最后一次出现的下标
        // 遍历时查找 target - nums[i] 是否已在表中
        // 先查后存，避免同一元素被重复使用
        // 时间复杂度 O(n)，空间复杂度 O(n)
        unordered_map<int, int> m;
        for (int i = 0; i < (int)nums.size(); i++) {
            if (m.count(target - nums[i])) return {m[target - nums[i]], i};
            m[nums[i]] = i;
        }
        return {};
    }
};
