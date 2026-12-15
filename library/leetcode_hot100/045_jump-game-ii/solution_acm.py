import sys

def main():
    # 算法思路: 贪心求最少跳跃次数, 每跳维护当前边界 cur_end 与全局最远 farthest。
    # 关键点: 遍历到倒数第二格即可; 到达 cur_end 时跳数加一并扩展边界。
    # 时间复杂度 O(n), 空间复杂度 O(1)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    if n <= 1:
        print(0)
        return
    jumps = 0
    cur_end = 0
    farthest = 0
    for i in range(n - 1):
        farthest = max(farthest, i + nums[i])
        if i == cur_end:
            jumps += 1
            cur_end = farthest
    print(jumps)

if __name__ == "__main__":
    main()
