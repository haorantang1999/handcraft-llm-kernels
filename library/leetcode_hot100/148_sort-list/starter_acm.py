import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    vals = list(map(int, data[1:1 + n]))
    # TODO: 对链表升序排序，输出节点值（空格分隔，末尾换行）

if __name__ == "__main__":
    main()
