def findDuplicate(nums):
    # 算法思路：把数组看作链表，下标 i 指向 nums[i]，重复元素会导致环的出现
    # 先用快慢指针在环中相遇，再让慢指针从起点出发与快指针同速前进
    # 两指针相遇处即环入口，环入口下标就是重复的数字
    # 满足不修改数组且只用常数空间的限制，时间复杂度 O(n)，空间复杂度 O(1)
    slow = fast = 0
    while True:
        slow = nums[slow]
        fast = nums[nums[fast]]
        if slow == fast:
            break
    slow = 0
    while slow != fast:
        slow = nums[slow]
        fast = nums[fast]
    return slow
