import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    it = iter(data)
    m = int(next(it))
    # TODO: 模拟最小栈，按顺序处理 m 个操作，输出每次 top / getMin 的结果

if __name__ == "__main__":
    main()
