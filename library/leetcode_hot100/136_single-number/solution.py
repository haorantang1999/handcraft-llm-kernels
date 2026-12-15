def singleNumber(nums):
    # 算法思路：利用异或运算，相同数字异或为 0，0 与任何数异或等于该数本身
    # 将全部元素异或一遍，成对出现的数字相互抵消，剩下的就是只出现一次的数字
    # 时间复杂度 O(n)，空间复杂度 O(1)
    x = 0
    for v in nums:
        x ^= v
    return x
