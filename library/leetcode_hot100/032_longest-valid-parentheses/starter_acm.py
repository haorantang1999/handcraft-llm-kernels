import sys

def main():
    lines = sys.stdin.read().splitlines()
    s = lines[0].strip() if lines else ''
    # TODO: 计算最长有效括号子串的长度并输出，末尾换行

if __name__ == "__main__":
    main()
