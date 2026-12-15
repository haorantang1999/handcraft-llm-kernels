import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    arr = data[1:1 + n]
    # TODO: 按层序数组构建二叉树，输出最大路径和

if __name__ == "__main__":
    main()
