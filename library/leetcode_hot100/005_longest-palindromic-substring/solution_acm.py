import sys

def main():
    # 算法思路：中心扩展法，以每个位置为回文中心向两侧扩散
    # 奇数长度回文中心为单个字符，偶数长度回文中心为相邻两字符
    # 易错点：扩展停止后 l、r 越出回文边界，回文长度为 r-l-1
    # 时间复杂度 O(n^2)，空间复杂度 O(1)
    lines = sys.stdin.read().splitlines()
    s = lines[0] if lines else ''
    n = len(s)
    best = ''
    for i in range(n):
        l = r = i  # 奇数长度回文，中心为单个字符
        while l >= 0 and r < n and s[l] == s[r]:
            l -= 1
            r += 1
        if r - l - 1 > len(best):
            best = s[l + 1:r]
        l, r = i, i + 1  # 偶数长度回文，中心为相邻两字符
        while l >= 0 and r < n and s[l] == s[r]:
            l -= 1
            r += 1
        if r - l - 1 > len(best):
            best = s[l + 1:r]
    print(best)

if __name__ == "__main__":
    main()
