import sys

def main():
    # ACM 版：读入 n 与 n 个字符串
    # 以排序后的字符串为键，把异位词分到同一组
    # 按分组顺序每组输出一行，组内单词用空格分隔
    # 时间复杂度 O(n * k log k)，空间复杂度 O(n * k)
    data = sys.stdin.read().strip().split()
    if not data:
        print()
        return
    n = int(data[0])
    strs = data[1:1 + n]
    idx = {}
    groups = []
    for s in strs:
        key = ''.join(sorted(s))
        if key not in idx:
            idx[key] = len(groups)
            groups.append([])
        groups[idx[key]].append(s)
    if not groups:
        print()
        return
    for g in groups:
        print(' '.join(g))

if __name__ == "__main__":
    main()
