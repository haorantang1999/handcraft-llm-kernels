import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    k = int(data[1])
    nums = list(map(int, data[2:2 + n]))
    if n == 0:
        print()
        return
    # 核心思路：三次翻转实现右移 k 位——先整体反转，再反转前 k 段
    # 与后 n-k 段，等价于把末尾 k 个元素搬到数组头部。
    # 关键步骤：先对 k 取模 n，避免 k 大于数组长度时越界或多余翻转。
    # 复杂度：时间 O(n)，空间 O(1)。
    k %= n

    def rev(l, r):
        while l < r:
            nums[l], nums[r] = nums[r], nums[l]
            l += 1
            r -= 1

    rev(0, n - 1)
    rev(0, k - 1)
    rev(k, n - 1)
    print(' '.join(map(str, nums)))

if __name__ == "__main__":
    main()
