import sys

def main():
    # ACM 版：从标准输入依次读入 n、nums 和 target
    # 算法与核心版一致：哈希表边遍历边查找补数
    # 命中时按空格分隔输出两个下标并结束
    # 时间复杂度 O(n)，空间复杂度 O(n)
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    target = int(data[1 + n])
    d = {}
    for i, v in enumerate(nums):
        if target - v in d:
            print(d[target - v], i)
            return
        d[v] = i

if __name__ == "__main__":
    main()
