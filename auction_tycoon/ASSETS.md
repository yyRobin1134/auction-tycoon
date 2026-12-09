# 图鉴数据来源

- `catalog.json` 记录游戏图鉴中的藏品品质、品类、占格和价格。
- `revealed_atlas.npz` 保存从游戏图鉴提取的 SIFT 特征、特征点位置和对应卡片属性。文件未附带图鉴原图。
- `item_priors.json` 保存对账通过的结算中按品质、品类、尺寸和价格汇总的藏品频次。
- `ml/residual_calibrator.onnx` 和 `ml/residual_calibrator_meta.json` 保存基于历史对局的数值特征及已对账结果训练的展示估值校准模型与归一化参数。
- `ml/item_embedder.onnx`、`ml/item_embeddings.npz`、`ml/rival_predictor.onnx`、`ml/rival_predictor_meta.json` 与 `ml/train_report.json` 保存脱敏后的轻量化藏品视觉嵌入推理权重（64×64 输入、96 维 L2 归一化类中心向量）及对手比例均值/标准差参数，同样不包含任何游戏原图或玩家对局截图。
- 1.2.18 的视觉索引包含一条由零差额结算裁图生成的 Z 级战术装备参考向量。
- 1.2.19 的经验频次表来自 90 局零差额结算。视觉模型使用 2,773 张已核验的本地裁图进行训练和留出验证，保留两条已核验的 Z 级参考向量。R2 和 R3 使用 89 局带终拍记录的数据。

上述识别数据按其分发授权随插件提供。游戏图鉴及其相关权利归原权利人。插件代码的 GPL-3.0-only 许可适用于本项目自有代码及文档。
