# workspace/ —— 你的纯手写白板沙盒

本目录受 `.vscode/settings.json`、`.cursorignore` 与 Web 端 Monaco 配置的三重保护：
**所有 AI 自动补全、参数提示、内联建议、代码问答在此目录内一律强制关闭。**

- `workspace/current/` —— `hclk start <ID> --mode handcraft|bughunt` 生成的作答文件。
- `workspace/mock/` —— `hclk mock` 生成的 45 分钟模拟套卷作答文件。

## 工作流

```bash
hclk list                                   # 查看题库与通关状态
hclk start T1-03 --mode handcraft           # 拉取空白模板
hclk judge T1-03                            # 四重门禁核验
hclk start T1-03 --mode bughunt --variant 2 # 静默 Bug 排错模式
hclk judge T1-03 --mode bughunt --variant 2
hclk stats                                  # 统计 + SM-2 复习计划
```

- 只有本目录是"零提示"区；`problems/**/reference.py` 是答案资产，请勿在通关前阅读。
- 判题永远在独立子进程中执行（CPU 题 15s / Triton 题 40s 硬超时），死循环不会拖垮服务。
