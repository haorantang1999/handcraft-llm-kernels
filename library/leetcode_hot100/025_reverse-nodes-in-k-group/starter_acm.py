import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    k = int(data[1])
    vals = list(map(int, data[2:2 + n]))
    # TODO: 每 k 个节点一组翻转链表（不足 k 个保持原序），输出节点值（空格分隔，末尾换行）

if __name__ == "__main__":
    main()
