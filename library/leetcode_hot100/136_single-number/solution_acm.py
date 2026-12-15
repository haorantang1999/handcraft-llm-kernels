import sys

def main():
    # 算法思路：利用异或运算，相同数字异或为 0，0 与任何数异或等于该数本身
    # 将所有元素异或一遍，成对出现的数字相互抵消，剩下的就是只出现一次的数字
    # 时间复杂度 O(n)，空间复杂度 O(1)
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    x = 0
    for v in nums:
        x ^= v
    print(x)

if __name__ == "__main__":
    main()
