import sys

def main():
    data = sys.stdin.read().splitlines()
    s = data[0] if len(data) > 0 else ""
    t = data[1] if len(data) > 1 else ""
    # TODO: 找出 s 中涵盖 t 的最短子串并输出；不存在则输出空行

if __name__ == "__main__":
    main()
