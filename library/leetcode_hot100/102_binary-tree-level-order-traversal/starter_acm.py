import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    arr = data[1:1 + n]
    # TODO: 按层序数组构建二叉树，按层输出每层节点值（每层一行，空格分隔；树为空输出空行）

if __name__ == "__main__":
    main()
