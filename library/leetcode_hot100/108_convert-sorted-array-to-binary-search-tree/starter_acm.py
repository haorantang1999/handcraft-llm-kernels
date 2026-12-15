import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    # TODO: 由升序数组构造平衡二叉搜索树，输出其层序表示（null 表示空节点，末尾多余 null 省略）

if __name__ == "__main__":
    main()
