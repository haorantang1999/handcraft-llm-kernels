class Solution {
    // 核心思路：两次二分，lower 求第一个 >= target 的下标，
    // upper 求第一个 > target 的下标，答案即 [lower, upper-1]。
    // 易错点：lower 越界或指向元素不等于 target 时返回 {-1, -1}。
    // 时间复杂度 O(log n)，空间复杂度 O(1)。
public:
    vector<int> searchRange(vector<int>& nums, int target) {
        auto lower = [&]() {
            int lo = 0, hi = (int)nums.size();
            while (lo < hi) {
                int mid = lo + (hi - lo) / 2;
                if (nums[mid] < target) lo = mid + 1;
                else hi = mid;
            }
            return lo;
        };
        auto upper = [&]() {
            int lo = 0, hi = (int)nums.size();
            while (lo < hi) {
                int mid = lo + (hi - lo) / 2;
                if (nums[mid] <= target) lo = mid + 1;
                else hi = mid;
            }
            return lo;
        };
        int l = lower();
        if (l == (int)nums.size() || nums[l] != target) return {-1, -1};
        return {l, upper() - 1};
    }
};
