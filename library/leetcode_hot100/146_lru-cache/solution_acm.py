import sys
from collections import OrderedDict

# 思路：哈希表保证 O(1) 查找，键的插入顺序即访问的新旧顺序。
# get 时先删除再重新插入该键以刷新为最新；put 更新或新增后检查容量。
# 易错点：超出容量时弹出最早插入的键，即迭代遇到的第一个键。
# 复杂度：get 与 put 均摊 O(1)，空间 O(capacity)。
def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    it = iter(data)
    capacity = int(next(it))
    m = int(next(it))
    d = OrderedDict()
    out = []
    for _ in range(m):
        op = next(it)
        if op == 'put':
            k = int(next(it)); v = int(next(it))
            if k in d:
                d.pop(k)
            d[k] = v
            if len(d) > capacity:
                d.popitem(last=False)
        else:
            k = int(next(it))
            if k in d:
                v = d.pop(k)
                d[k] = v
                out.append(str(v))
            else:
                out.append('-1')
    sys.stdout.write('\n'.join(out) + ('\n' if out else ''))

if __name__ == "__main__":
    main()
