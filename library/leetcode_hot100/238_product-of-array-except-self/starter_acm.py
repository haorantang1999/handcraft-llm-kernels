import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    # TODO: 计算除自身以外数组的乘积并输出（空格分隔，末尾换行）

if __name__ == "__main__":
    main()
