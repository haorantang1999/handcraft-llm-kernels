import sys

def main():
    # 算法思路：从右向左找第一个 nums[i] < nums[i+1] 的下降点 i
    # 再从右向左找第一个大于 nums[i] 的数与之交换，最后反转 i 之后区间使其升序
    # 易错点：整个序列为降序（i<0）时直接反转整个数组；查找时跳过相等元素
    # 时间复杂度 O(n)，空间复杂度 O(1)
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    i = n - 2
    while i >= 0 and nums[i] >= nums[i + 1]:
        i -= 1
    if i >= 0:
        j = n - 1
        while j > i and nums[j] <= nums[i]:
            j -= 1
        nums[i], nums[j] = nums[j], nums[i]  # 交换后 i 右侧仍保持降序
    l, r = i + 1, n - 1
    while l < r:
        nums[l], nums[r] = nums[r], nums[l]  # 反转后缀得到最小的升序排列
        l += 1
        r -= 1
    print(' '.join(map(str, nums)))

if __name__ == "__main__":
    main()
