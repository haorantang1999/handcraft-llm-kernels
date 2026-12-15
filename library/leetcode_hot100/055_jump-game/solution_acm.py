import sys

def main():
    # 算法思路: 贪心。reach 维护能到达的最远下标, 逐格更新。
    # 关键点: 当前下标超过 reach 时无法继续, 输出 false。
    # 时间复杂度 O(n), 空间复杂度 O(1)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    reach = 0
    for i, v in enumerate(nums):
        if i > reach:
            print('false')
            return
        reach = max(reach, i + v)
    print('true')

if __name__ == "__main__":
    main()
