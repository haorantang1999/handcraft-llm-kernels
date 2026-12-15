import sys

def main():
    lines = sys.stdin.read().splitlines()
    a = lines[0] if lines else ''
    b = lines[1] if len(lines) > 1 else ''
    # TODO: 求最小编辑距离并输出

if __name__ == "__main__":
    main()
