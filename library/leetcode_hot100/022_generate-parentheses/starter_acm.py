import sys

def main():
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    # TODO: 输出所有有效括号组合，每个一行

if __name__ == "__main__":
    main()
