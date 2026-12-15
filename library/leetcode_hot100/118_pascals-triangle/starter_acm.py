import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    num_rows = int(data[0])
    # TODO: 生成杨辉三角前 num_rows 行并逐行输出（每行整数空格分隔，末尾换行）

if __name__ == "__main__":
    main()
