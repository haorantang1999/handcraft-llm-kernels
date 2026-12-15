def productExceptSelf(nums):
    # 核心思路：两趟扫描——先从左到右累乘前缀积，再从右到左累乘后缀积，
    # res[i] 最终为除 nums[i] 外所有元素的乘积，全程不使用除法。
    # 关键步骤：前缀趟先赋值再累乘，后缀趟先累乘再乘入结果；
    # 不依赖除法，因此输入含 0 时同样正确。
    # 复杂度：时间 O(n)，空间 O(1)（不计返回数组）。
    n = len(nums)
    res = [1] * n
    prefix = 1
    for i in range(n):
        res[i] = prefix
        prefix *= nums[i]
    suffix = 1
    for i in range(n - 1, -1, -1):
        res[i] *= suffix
        suffix *= nums[i]
    return res
