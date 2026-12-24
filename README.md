# 拍卖大亨

![GitHub Downloads (all assets, all releases)](https://img.shields.io/github/downloads/yyRobin1134/auction-tycoon/total)

绝区零一条龙的富豪场拍卖插件。结合盘面、图鉴和已确认线索估价，在预算内选择线索。默认只分析，可在应用设置中启用自动购买和限价跟拍。

1.2.60 在终拍倒计时内模拟隐藏藏品。浮窗标出「实时终拍」时，新估价已生效。自动出价会额外检查能否收回成本，估价上调不会放宽原限价。信息不足或模型未及时返回时，沿用原策略。

适用于一条龙 2.6.1 或更新版本，使用简体中文、1920×1080 游戏客户区。下载 Release 中的 `auction_tycoon.zip`，在一条龙「插件管理」选择「导入 ZIP」。

[操作与估价说明](auction_tycoon/README.md) · [代码许可证](LICENSE) · [图鉴数据来源](auction_tycoon/ASSETS.md)

## 本地回放与训练

`python -m unittest discover -s tests` 使用仓库内的测试数据。需要额外验证本地对局时，将环境变量 `AUCTION_TYCOON_DATA_DIR` 指向一条龙的 `plugin_data/auction_tycoon` 目录。训练和评估也读取该变量，并支持用 `--data-dir` 指定数据目录。

自己的对局结算样本和复盘保存在本机。

Copyright (C) 2026 yyRobin1134. 本项目代码按 GPL-3.0-only 授权。
