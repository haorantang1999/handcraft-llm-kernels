import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    it = iter(data)
    capacity = int(next(it))
    m = int(next(it))
    # TODO: 实现 LRU 缓存，按顺序处理操作并输出 get 的结果

if __name__ == "__main__":
    main()
