import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    pairs = []
    p = 1
    for _ in range(n):
        v = int(data[p]); r = int(data[p + 1]); p += 2
        pairs.append((v, r))
    # TODO: 按 (val, random下标) 构建链表并深拷贝，输出复制链表中每行的 val 与其 random 下标

if __name__ == "__main__":
    main()
