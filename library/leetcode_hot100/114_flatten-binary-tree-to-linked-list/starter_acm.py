import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    arr = data[1:1 + n]
    # TODO: 按层序数组构建二叉树，原地展开为链表，输出链表节点值（即前序顺序，空格分隔）

if __name__ == "__main__":
    main()
