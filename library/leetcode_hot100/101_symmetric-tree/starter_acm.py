import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    arr = data[1:1 + n]
    # TODO: 按层序数组 arr 构建二叉树，输出 true 或 false 表示是否轴对称

if __name__ == "__main__":
    main()
