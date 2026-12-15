def groupAnagrams(strs):
    # 核心思路：互为字母异位词的字符串排序后完全相同
    # 用排序结果作键，idx 记录键对应的组下标，groups 存放各组
    # 键首次出现时新建分组，之后直接追加到对应组
    # 时间复杂度 O(n * k log k)，空间复杂度 O(n * k)
    idx = {}
    groups = []
    for s in strs:
        key = ''.join(sorted(s))
        if key not in idx:
            idx[key] = len(groups)
            groups.append([])
        groups[idx[key]].append(s)
    return groups
