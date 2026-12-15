import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    m = int(data[0]); n = int(data[1])
    idx = 2
    nums1 = list(map(int, data[idx:idx + m])); idx += m
    nums2 = list(map(int, data[idx:idx + n]))
    # TODO: 计算两个正序数组的中位数并输出（保留 1 位小数）

if __name__ == "__main__":
    main()
