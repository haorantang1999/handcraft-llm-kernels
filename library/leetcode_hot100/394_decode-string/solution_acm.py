import sys

def decode(s):
    # 算法思路: 栈模拟解码, 遇到 [ 把当前字符串与次数入栈, 遇到 ] 弹出并按次数拼接。
    # 关键点: 数字可能多位需累加; 嵌套括号由栈的先进后出保证。
    # 时间复杂度 O(解码后字符串长度), 空间复杂度 O(解码后字符串长度)。
    stack = []
    cur_num = 0
    cur_str = ''
    for ch in s:
        if ch.isdigit():
            cur_num = cur_num * 10 + int(ch)
        elif ch == '[':
            stack.append((cur_str, cur_num))
            cur_str = ''
            cur_num = 0
        elif ch == ']':
            pre, num = stack.pop()
            cur_str = pre + cur_str * num
        else:
            cur_str += ch
    return cur_str

def main():
    # 算法思路: 读取字符串调用 decode 并输出解码结果。
    # 关键点: 输入只有一个测试串, 直接打印即可。
    # 时间复杂度 O(解码后字符串长度), 空间复杂度 O(解码后字符串长度)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    s = data[0]
    print(decode(s))

if __name__ == "__main__":
    main()
