import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    s = data[0]
    # TODO: 输出每个片段长度（空格分隔，末尾换行）

if __name__ == "__main__":
    main()
