# AlphaPulse 0.1.0

## 本版内容
- 建立 `AlphaPulse` 初始工程结构与跨助手维护规范（`AGENTS.md`）。
- 完成自选股配置（默认 `NVDA`, `AAPL`, `MSFT`, `TSLA`, `META` 及基准 `SPY`）、三角色概率合成算法、Brier Score 校准度评分函数与本地 SQLite 落库闭环。
- 提供根目录 `run.py` 与 `Launch-AlphaPulse.cmd` 启动入口，内置零外部依赖 `--demo-tick` 演示管线。

## 运行与验证方式
```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe run.py --demo-tick
```
