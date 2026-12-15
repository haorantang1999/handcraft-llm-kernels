class Solution {
    // 算法思路：中心扩展法，以每个位置为回文中心向两侧扩散
    // 奇数长度回文中心为单个字符，偶数长度回文中心为相邻两个字符
    // 易错点：扩展停止后 l、r 越界，回文长度为 r-l-1，起点为 l+1
    // 时间复杂度 O(n^2)，空间复杂度 O(1)
public:
    string longestPalindrome(string s) {
        int n = (int)s.size();
        string best;
        for (int i = 0; i < n; i++) {
            int l = i, r = i;  // 奇数长度回文中心
            while (l >= 0 && r < n && s[l] == s[r]) { l--; r++; }
            if (r - l - 1 > (int)best.size()) best = s.substr(l + 1, r - l - 1);
            l = i; r = i + 1;  // 偶数长度回文中心
            while (l >= 0 && r < n && s[l] == s[r]) { l--; r++; }
            if (r - l - 1 > (int)best.size()) best = s.substr(l + 1, r - l - 1);
        }
        return best;
    }
};
