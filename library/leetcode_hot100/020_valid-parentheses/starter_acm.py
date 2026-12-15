import sys

def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    s = data[0]
    # TODO: 用栈判断括号是否有效，输出 true / false

if __name__ == "__main__":
    main()
