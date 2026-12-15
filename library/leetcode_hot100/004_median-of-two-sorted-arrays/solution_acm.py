import sys

def main():
    # 核心思路：读入两个有序数组后，对较短者二分切分点 i，
    # 使左半元素数固定为 (a+b+1)//2 且左半最大值不超过右半最小值。
    # 易错点：边界 i==0 或 i==a 时分别取另一数组元素，输出保留 1 位小数。
    # 时间复杂度 O(log min(m,n))，空间复杂度 O(1)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    m = int(data[0]); n = int(data[1])
    idx = 2
    nums1 = list(map(int, data[idx:idx + m])); idx += m
    nums2 = list(map(int, data[idx:idx + n]))
    A, B = nums1, nums2
    if len(A) > len(B):
        A, B = B, A
    a, b = len(A), len(B)
    lo, hi = 0, a
    total_left = (a + b + 1) // 2
    while lo <= hi:
        i = (lo + hi) // 2
        j = total_left - i
        if i < a and A[i] < B[j - 1]:
            lo = i + 1
        elif i > 0 and A[i - 1] > B[j]:
            hi = i - 1
        else:
            if i == 0:
                max_left = B[j - 1]
            elif j == 0:
                max_left = A[i - 1]
            else:
                max_left = max(A[i - 1], B[j - 1])
            if (a + b) % 2 == 1:
                print(f"{float(max_left):.1f}")
                return
            if i == a:
                min_right = B[j]
            elif j == b:
                min_right = A[i]
            else:
                min_right = min(A[i], B[j])
            print(f"{(max_left + min_right) / 2.0:.1f}")
            return

if __name__ == "__main__":
    main()
