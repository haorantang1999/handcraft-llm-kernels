import sys

def main():
    # ACM 版：读入 n、nums 与 k，输出和为 k 的子数组个数
    # 前缀和加哈希表，先查 pre - k 再更新计数
    # 时间复杂度 O(n)，空间复杂度 O(n)
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    k = int(data[1 + n])
    cnt = {0: 1}
    pre = 0
    ans = 0
    for x in nums:
        pre += x
        ans += cnt.get(pre - k, 0)
        cnt[pre] = cnt.get(pre, 0) + 1
    print(ans)

if __name__ == "__main__":
    main()
