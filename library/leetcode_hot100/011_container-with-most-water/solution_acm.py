import sys

def main():
    # ACM 版：读入 n 与 height，输出最大盛水量
    # 双指针相向移动，每次移动较矮的一侧
    # 时间复杂度 O(n)，空间复杂度 O(1)
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    height = list(map(int, data[1:1 + n]))
    l, r = 0, n - 1
    ans = 0
    while l < r:
        ans = max(ans, min(height[l], height[r]) * (r - l))
        if height[l] < height[r]:
            l += 1
        else:
            r -= 1
    print(ans)

if __name__ == "__main__":
    main()
