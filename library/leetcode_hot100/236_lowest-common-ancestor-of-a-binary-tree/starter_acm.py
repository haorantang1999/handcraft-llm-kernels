import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    arr = data[1:1 + n]
    p = int(data[1 + n])
    q = int(data[2 + n])
    # TODO: 按层序数组构建二叉树，输出 p 与 q 的最近公共祖先的节点值

if __name__ == "__main__":
    main()
