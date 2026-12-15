import sys

def main():
    # ACM 版：读入 n 与 height，输出可接的雨水总量
    # 双指针维护两侧最大值，结算较矮一侧的水量
    # 时间复杂度 O(n)，空间复杂度 O(1)
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    height = list(map(int, data[1:1 + n]))
    l, r = 0, n - 1
    lmax = rmax = 0
    ans = 0
    while l <= r:
        if lmax <= rmax:
            lmax = max(lmax, height[l])
            ans += lmax - height[l]
            l += 1
        else:
            rmax = max(rmax, height[r])
            ans += rmax - height[r]
            r -= 1
    print(ans)

if __name__ == "__main__":
    main()
