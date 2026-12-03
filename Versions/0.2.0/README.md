# AlphaPulse 0.2.0

本版加入 yfinance 常规交易时段已结束小时 K 线、量价指标、Yahoo / Google RSS 及可选 Finnhub 新闻去重。SQLite 保存事件和首次收到的 UTC 时间。

`.venv` 依赖检查、7 项单测、Python 演示及 Windows 启动器演示均通过。真实采集入口为 `Launch-AlphaPulse.cmd --collect-now`。

实测从 Yahoo Finance 获取 6 个标的的量价数据，从 Google RSS 入库 247 条新闻。该次运行中 Yahoo RSS 连接超时。

下一版加入结构化预测与小时调度。
