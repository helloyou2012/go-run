# models/

| 文件 | 用途 | 默认启用 | 运行依赖 |
|---|---|---|---|
| `cnn.npz` | 小 CNN 交点分类器(10 页真值微调,159/168) | 是 | 纯 numpy |
| `cnn_prev_best.npz` | 上一阶段权重(158/168,对照) | 否 | 纯 numpy |
| `cnn_scratch.npz` | 从零重训权重(156/168,对照) | 否 | 纯 numpy |
| `model.npz` | 岭回归交点分类器(155/168,对照) | 否(`GO_USE_MODEL=1`) | 纯 numpy |
| `vision_head.pt` | ResNet18 视觉分类头(161/168,实验) | 否 | torch + torchvision |

## cnn.npz

* 输入:交点 16×16 BGR 补丁,归一化到 `[0,1]`;
* 结构:`conv(3→8,3×3) → maxpool → conv(8→16,3×3) → maxpool → fc(64) → fc(3)`;
* 推理:`cnn_model.CNN` 纯 numpy 前向,不需要 torch;
* 当前权重:在 10 页 / 168 图真值上微调,整图全对 159/168;
* 重训:
  * `uv run python training/train_cnn.py`(仅真值)
  * `uv run python training/train_synth_finetune.py`(合成预训练 + 真值微调)
  * `.venv-torch/bin/python training/train_torch.py`(PyTorch 训练,导出同格式)

重训会覆盖 `cnn.npz`。`cnn_prev_best.npz` / `cnn_scratch.npz` 是重训过程中的对照
权重,程序默认只读取 `cnn.npz`。实测结果见
[docs/ALGORITHMS.md](../docs/ALGORITHMS.md)。

## model.npz

岭回归权重 `W, b, mu, sd`,特征由 `go_board_recognizer.stone_patch_feat` 提取。
重训:`uv run python training/train_model.py`。10 页真值下整图全对 155/168,仍低于
小 CNN,仅作对照。

## vision_head.pt

ResNet18 冻结特征(512 维)上的 `Linear(512→128) → ReLU → Linear(128→3)` 分类头,
以 `{"head": state_dict}` 保存。由 `training/train_vision.py` 生成;更新真值后
整图全对 **161/168**,是当前数值最好的分类器,但推理需要 torch + torchvision。
`tests/bench_algorithms.py` 在 torch 环境中评估它与三分类器融合。
