import sys

def main():
    # ACM 版：读入 n 与 nums，输出所有和为 0 的三元组
    # 排序加双指针，跳过重复元素避免重复结果
    # 每个三元组一行，元素用空格分隔
    # 时间复杂度 O(n^2)，空间复杂度 O(1)（不计结果）
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    nums.sort()
    res = []
    for i in range(n - 2):
        if i > 0 and nums[i] == nums[i - 1]:
            continue
        l, r = i + 1, n - 1
        while l < r:
            s = nums[i] + nums[l] + nums[r]
            if s < 0:
                l += 1
            elif s > 0:
                r -= 1
            else:
                res.append([nums[i], nums[l], nums[r]])
                while l < r and nums[l] == nums[l + 1]:
                    l += 1
                while l < r and nums[r] == nums[r - 1]:
                    r -= 1
                l += 1
                r -= 1
    if res:
        print('\n'.join(' '.join(map(str, t)) for t in res))
    else:
        print()

if __name__ == "__main__":
    main()
