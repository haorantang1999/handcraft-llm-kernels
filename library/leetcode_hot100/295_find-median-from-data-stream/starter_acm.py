import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    it = iter(data)
    m = int(next(it))
    # TODO: 实现数据流中位数，处理操作并输出 findMedian 的结果（每行一个）

if __name__ == "__main__":
    main()
