import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    it = iter(data)
    k = int(next(it))
    lists = []
    for _ in range(k):
        n = int(next(it))
        vals = [int(next(it)) for _ in range(n)]
        lists.append(vals)
    # TODO: 合并 k 个升序链表，输出节点值（空格分隔，末尾换行）

if __name__ == "__main__":
    main()
