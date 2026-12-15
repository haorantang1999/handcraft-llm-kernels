class Solution {
public:
    vector<int> maxSlidingWindow(vector<int>& nums, int k) {
        // 核心思路：维护单调递减队列（存下标），队首始终是当前窗口最大值。
        // 关键步骤：入队前弹出队尾所有不大于当前值的下标；滑出窗口的下标
        // （即 q.front() <= i-k）从队首弹出；i >= k-1 后每步记录一次队首值。
        // 复杂度：时间 O(n)（每个下标进出队列各一次），空间 O(k)。
        deque<int> q;
        vector<int> res;
        for (int i = 0; i < (int)nums.size(); i++) {
            while (!q.empty() && nums[q.back()] <= nums[i]) q.pop_back();
            q.push_back(i);
            if (q.front() <= i - k) q.pop_front();
            if (i >= k - 1) res.push_back(nums[q.front()]);
        }
        return res;
    }
};
