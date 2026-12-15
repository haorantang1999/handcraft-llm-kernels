import sys

def main():
    data = sys.stdin.read().split()
    if not data:
        return
    n = int(data[0])
    m = int(data[1])
    prerequisites = []
    idx = 2
    for _ in range(m):
        a = int(data[idx])
        b = int(data[idx + 1])
        idx += 2
        prerequisites.append([a, b])
    # TODO: 拓扑排序判断能否完成所有课程，输出 true 或 false

if __name__ == "__main__":
    main()
