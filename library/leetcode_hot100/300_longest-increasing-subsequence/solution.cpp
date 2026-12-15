class Solution {
public:
    int lengthOfLIS(vector<int>& nums) {
        // 算法思路：贪心加二分。tails[i] 记录长度为 i+1 的递增子序列的最小末尾值，
        // tails 保持严格单调递增，可用 lower_bound 二分定位。
        // 关键点：用 x 覆盖第一个不小于 x 的位置，使末尾值尽量小；
        // 找不到则追加到尾部，此时最长长度加一。
        // 时间复杂度 O(n log n)，空间复杂度 O(n)。
        vector<int> tails;
        for (int x : nums) {
            auto it = lower_bound(tails.begin(), tails.end(), x);
            if (it == tails.end()) tails.push_back(x);
            else *it = x;
        }
        return (int)tails.size();
    }
};
