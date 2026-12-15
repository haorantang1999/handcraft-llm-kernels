class Solution {
public:
    // 算法思路: 一次遍历。min_price 记录历史最低价, 每天计算当天卖出的收益。
    // 关键点: 先更新最低价再更新答案, 保证卖出日不早于买入日。
    // 时间复杂度 O(n), 空间复杂度 O(1)。
    int maxProfit(vector<int>& prices) {
        int min_price = INT_MAX, ans = 0;
        for (int p : prices) {
            min_price = min(min_price, p);
            ans = max(ans, p - min_price);
        }
        return ans;
    }
};
