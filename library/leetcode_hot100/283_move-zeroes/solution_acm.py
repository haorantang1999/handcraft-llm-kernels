import sys

def main():
    # ACM 版：读入 n 与 nums，处理后按空格输出整个数组
    # 双指针把非零元素前移、零后移，保持相对顺序
    # 时间复杂度 O(n)，空间复杂度 O(1)
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    j = 0
    for i in range(n):
        if nums[i] != 0:
            nums[i], nums[j] = nums[j], nums[i]
            j += 1
    print(' '.join(map(str, nums)))

if __name__ == "__main__":
    main()
