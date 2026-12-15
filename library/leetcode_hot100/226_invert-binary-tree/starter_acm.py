import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    arr = data[1:1 + n]
    # TODO: 按层序数组 arr 构建二叉树并翻转，输出翻转后的层序（空节点用 null，末尾 null 省略）

if __name__ == "__main__":
    main()
