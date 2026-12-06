# go-run · 围棋棋谱图片识别 → 真实坐标

输入棋盘图片,输出盘面上每颗棋子的**真实坐标**(围棋坐标 / SGF / JSON / ASCII 图)。

支持两类输入:

* **单张完整棋盘**:截图、正射照片、9/13/19 路自动识别;
* **棋书习题页**(如 `data/pages/1.jpg`~`10.jpg`):一页多张小图自动切分,任意 `n×m`
  路局部棋盘,边缘溢出边框的半颗棋子也能正确识别。

## 目录结构

```
go-run/
├── go_board_recognizer.py   # 核心库 + 命令行入口
├── cnn_model.py             # 纯 numpy 小 CNN(推理与 numpy 训练共用)
├── data/
│   ├── pages/               # 原始棋书扫描页 1.jpg ~ 10.jpg
│   └── truth/               # 人工校正真值 1_corrected.json ~ 10_corrected.json
├── models/
│   ├── cnn.npz              # 默认交点分类器(新真值微调,159/168)
│   ├── cnn_prev_best.npz    # 上一阶段权重(158/168,对照)
│   ├── cnn_scratch.npz      # 从零重训权重(156/168,对照)
│   ├── model.npz            # 岭回归对照模型(默认关闭)
│   └── vision_head.pt       # ResNet18 视觉分类头(161/168,需 torch)
├── scripts/                 # 人工核对与最终产出
│   ├── edit_server.py       # 上传图片的本地校准 Web 工具
│   ├── editor.html          # 校准页面
│   ├── make_edit.py         # 批量生成静态修正页
│   ├── verify.py            # 生成目视核对图
│   └── finalize.py          # 以修正真值产出最终 JSON/SGF
├── training/                # 训练脚本与共享数据工具
│   ├── common.py            # 路径、真值读取、补丁提取、合成数据
│   ├── train_cnn.py         # 纯 numpy CNN(真值训练)
│   ├── train_synth_finetune.py  # 合成预训练 + 真值微调
│   ├── train_torch.py       # PyTorch 训练并导出 numpy 权重
│   ├── train_vision.py      # ImageNet ResNet18 特征 + 分类头
│   ├── train_model.py       # 岭回归对照
│   ├── train_yolo.py        # YOLO 合成数据训练(实验)
│   └── train_yolo_ft.py     # YOLO 域适配 + 留一评估(实验)
├── tests/
│   ├── test_recognizer.py   # 合成棋盘回归(要求 100%)
│   ├── test_real_truth.py   # 真实棋书页真值回归
│   ├── test_edit_server.py  # 校准工具识别接口测试
│   └── bench_algorithms.py  # 所有算法统一口径对比
├── lib/
│   └── make_boards.py       # 合成棋盘/棋书页生成器(测试与训练共用)
├── tools/
│   └── tune_thresholds.py   # 环形阈值分类器标定
├── docs/
│   ├── ALGORITHMS.md        # 算法原理、基准结果、误差分析
│   └── DATA.md              # 数据/真值格式与人工修正流程
├── out/                     # 生成的 JSON / SGF / HTML / 核对图
├── experiments/             # YOLO 数据集与训练 runs(可再生成)
├── pyproject.toml
└── uv.lock
```

## 安装

项目用 [uv](https://docs.astral.sh/uv/) 管理,镜像源(清华)已写入 `pyproject.toml`:

```bash
uv sync
```

默认环境只需要 `numpy` + `opencv-python-headless`。训练/评估 ResNet18、YOLO 需要单独的
Python 3.13 torch 环境(见[训练](#训练))。

## 快速开始

```bash
# 整页多棋图:打印每个棋图的 ASCII / 坐标 / SGF
uv run python go_board_recognizer.py data/pages/1.jpg

# 导出 JSON / SGF / 调试叠加图
uv run python go_board_recognizer.py data/pages/1.jpg \
    --json out/1.json --sgf out/1.sgf --debug out/1.debug.png

# 完整棋盘已知路数时显式指定(极密集局面更稳)
uv run python go_board_recognizer.py board.jpg --size 19
```

作为库:

```python
from go_board_recognizer import recognize_file

res = recognize_file("data/pages/1.jpg")
for d in res["diagrams"]:
    d["size"]   # [nx, ny]
    d["black"]  # ["B10", "D10", ...]  围棋坐标
    d["white"]  # [...]
    d["sgf"]    # "(;GM[1]FF[4]SZ[10]AB[..]AW[..])"
    d["ascii"]  # 文本棋盘
```

### 坐标约定

* 列用字母 `A B C D E F G H J K ...`(**跳过 I**),从左到右;
* 行用数字,从**下**往上(`1` 在最下行);
* 局部棋图以**该图左下角为 A1**(图内相对坐标);完整棋盘即标准棋盘坐标;
* SGF 用 `AB`/`AW` 摆子格式,`SZ[n]` 或 `SZ[nx:ny]`(矩形);
* `--debug` 叠加图:红圈=黑子、蓝圈=白子、绿框=棋图边界。

## 识别流水线

1. **页面切分**:边缘/连通域检测,按阅读顺序排出每个棋图;过滤标题、页眉,去除嵌套重复;
2. **网格拟合**:概率 Hough 线段 → 横纵独立聚类 → 等间距鲁棒拟合(最小二乘 + 离群修剪),
   路数由投影证据自动判定;正射失败时回退四边形定位 + 透视校正;
3. **先定格子再定棋子**:检测黑/白棋子中心,用其规则格距校正双倍密度/漏线;
   若格距接近但石心到格线残差较大,也按石心重拟合相位,再分类,
   避免“错格线 → 错棋子”的连锁错误;
4. **棋子分类**:默认使用 `models/cnn.npz` 小 CNN(浅色扫描页);木质/合成盘自动回退
   环形边缘阈值法;可选岭回归对照。边界交叉点只取盘内半圆盘,正确处理溢出半子;
5. **坐标输出**:围棋坐标 / SGF / JSON / ASCII。

环境变量开关:

| 变量 | 作用 |
|---|---|
| `GO_NO_CNN=1` | 强制关闭 CNN,使用环形阈值分类器 |
| `GO_USE_MODEL=1` | 启用岭回归分类器(`models/model.npz`,默认关闭) |

## 算法对比(2026-12-06,1–10 页真值重训)

统一口径:10 页 **168 张**真实棋图,默认流水线尺寸判对 **162/168**;整图全对按 168 计,
逐点准确率也按这 168 张统计。

| 算法 | 整图全对 | 逐点准确率 | 结论 |
|---|---:|---:|---|
| **小 CNN(默认)** | **159/168** | **99.91%** | **最佳纯 numpy 方案** |
| ResNet18 视觉 | **161/168** | **99.99%** | 数值最好,但需要 torch |
| 岭回归 | 155/168 | 99.91% | 纯 numpy 对照 |
| 对角线阈值 `classify_diag` | 147/168 | 99.59% | 次优纯规则方法 |
| vote3(A×对角线×ResNet18) | 159/168 | 99.95% | 不优于 ResNet18 |
| 环形阈值(兜底) | 122/168 | 99.52% | 稳定但精度低 |

> YOLO 旧实验只覆盖 1–4 页,未在 10 页上重训;结论仍是不适合本任务。

关键结论:

* **默认保留纯 numpy 小 CNN**:159/168,10 页 168 图约 9.6s,不需要 torch;
* **ResNet18 仍是数值最好的分类器**(161/168),但需要 torch + torchvision;
* 三分类器融合 159/168,不优于单独 ResNet18,不建议默认启用;
* 尺寸判对 162/168;剩余 6 张为格线多/少一列(6#8、8#1、9#3/#8/#11/#12),
  另有 3 张少量交点误判(1#2、2#9、3#13)。

完整方法、误差清单和复现命令见 [docs/ALGORITHMS.md](docs/ALGORITHMS.md)。

## 人工核对 / 修正 / 最终产出

自动识别在"浅描边 + 重遮挡 + JPEG"的棋书扫描上仍有残差,提供人工闭环。

### 交互式校准工具(推荐)

```bash
uv run python scripts/edit_server.py
# 默认自动打开 http://127.0.0.1:8765/

# 需要 ResNet18 / 三分类器融合时(需 torch 环境):
.venv-torch/bin/python scripts/edit_server.py
```

使用流程:

1. 选择或拖拽上传棋盘图片(单张棋盘、棋书多棋图页均可);已有修正结果时,先选图片,
   再点「加载修正 JSON」继续编辑;
2. 可选手动指定 9/13/19 路,默认自动判断;
3. 「识别方案」下拉可切换:**小 CNN(默认)** / 岭回归 / 环形阈值 / 对角线阈值 /
   **ResNet18** / 三分类器融合。切换后点「开始识别」整页重识别,或对单张图点
   「重新分类」按当前格线重新分类;
   > ResNet18 / 融合需要 torch,请用 `.venv-torch/bin/python scripts/edit_server.py` 启动;
   > 默认 `uv run python` 环境支持前四种纯 numpy 方案。
4. 识别后逐图核对:
   * 点击交叉点:空 → 黑 → 白 → 空;
   * `Shift+点击`:直接切换白子;
   * 右键:清空该点;
   * `+上行 / +左列` 等按钮补漏行/漏列,`-` 按钮删除多余行列;
   * 格线与底图不齐时,用「格线」`← → ↑ ↓` 微调(Shift 每次 5px),
     「缩小 / 放大」调整间距(Shift 每次 5%),「重置」恢复自动结果;
   * **自动对齐**:按黑子中心重新拟合规则格线并重新分类,适合整体偏移/尺度不对;
   * **整格← → ↑ ↓**:整格平移并重新分类;自动对齐落在一格外时,再点一次即可;
   * **重新分类**:手动调整格线后,按当前格线重新识别棋子;
   * 绿点=空、红圈=黑、蓝圈=白;
5. **导出修正 JSON** 或单图 **导出 SGF**。

> 识别会自动去掉落在棋图框外的首/末行或列(相邻棋图线、装饰外框),以及框外
> 完全空白的行/列,避免出现“多一行/一列”的偏移;如果确实需要,用 `+行/+列`
> 可以补回来。若初始识别出的棋子数明显偏少,或石心到格线的残差较大(相位/轻微
> 尺度偏差),还会自动按棋子中心重拟合该轴并重新分类。该逻辑已合并进核心流水线,
> 命令行/基准测试同样生效。

图片只在本地处理,不会上传到外网。可选参数:

```bash
uv run python scripts/edit_server.py --port 9000 --no-browser
```

### 批量静态页与最终产出

```bash
# 默认处理 data/pages/1.jpg ~ 10.jpg,生成 out/edit_N.html
uv run python scripts/make_edit.py

uv run python scripts/finalize.py                 # 以修正真值为权威 → out/final_N.json + SGF
uv run python scripts/verify.py                   # 目视核对图 out/verify_N.png
uv run python tests/test_real_truth.py            # 真值回归,输出自动准确率
```

把 Web 工具或静态页导出的 `N_corrected.json` 放回 `data/truth/`,再运行
`scripts/finalize.py` 即可产出最终结果。真值格式与完整流程见
[docs/DATA.md](docs/DATA.md)。

## 训练

默认环境(纯 numpy):

```bash
uv run python training/train_cnn.py              # 168 图真值训练 → models/cnn.npz
uv run python training/train_synth_finetune.py   # 合成预训练 + 真值微调 → models/cnn.npz
uv run python training/train_model.py            # 岭回归对照 → models/model.npz
```

PyTorch 环境(Python 3.13;主环境 Python 3.14 暂无 torch 轮子):

```bash
uv venv --python 3.13 .venv-torch
uv pip install --python .venv-torch/bin/python -i https://pypi.tuna.tsinghua.edu.cn/simple \
    torch numpy opencv-python-headless torchvision ultralytics

.venv-torch/bin/python training/train_torch.py    # 训练并导出 models/cnn.npz
.venv-torch/bin/python training/train_vision.py   # 训练 → models/vision_head.pt
```

YOLO 实验(效果不佳,仅作对照):

```bash
.venv-torch/bin/python training/train_yolo.py     # 合成数据训练 → experiments/runs/stones
.venv-torch/bin/python training/train_yolo_ft.py  # 真值域适配 + 按页留一
```

> 当前 `models/cnn.npz` 为在 10 页 / 168 图真值上微调的权重(159/168);
> `cnn_prev_best.npz` 是上一阶段权重(158/168),`cnn_scratch.npz` 是从零重训结果(156/168),
> 仅作对照。重新运行训练脚本会覆盖 `cnn.npz`。
> 训练脚本只使用 `data/truth` 中尺寸与自动网格对齐的棋图(当前 162/168;
> 其余 6 张尺寸未对齐的棋图会被跳过)。

## 测试与基准

```bash
# 合成棋盘:木质/浅色/带数字/密集/空盘/9/13/19 路,要求逐点 100%
uv run python tests/test_recognizer.py

# 真实棋书页:人工真值回归(当前 159/168)
uv run python tests/test_real_truth.py

# 人工校准 Web 工具的识别接口
uv run python tests/test_edit_server.py

# 所有算法统一对比(纯 numpy 方案)
uv run python tests/bench_algorithms.py

# 追加 ResNet18 / 三模型融合(YOLO 旧权重只覆盖 1–4 页)
.venv-torch/bin/python tests/bench_algorithms.py

# 环形阈值参数标定(会跑大量组合,较慢)
uv run python tools/tune_thresholds.py
```

## 已知限制

* **极密集局面**(≈78% 覆盖):自动路数可能少判一路,建议 `--size` 显式指定;
* **大透视/旋转照片**:自动对齐不稳,建议正射截图或目视核对 `--debug`;
* **剩余误差**:3 张少量交点误判(1#2、2#9、3#13),另有 6 张格线多/少一列
  (6#8、8#1、9#3/#8/#11/#12);
* 单张图片只能识别**当前盘面**,不含着手顺序;死活/提子状态需人工判断。

## 文档索引

* [docs/ALGORITHMS.md](docs/ALGORITHMS.md) — 算法原理、基准方法、结果与误差分析
* [docs/DATA.md](docs/DATA.md) — 数据/真值 JSON 格式、人工修正与产出流程
* [models/README.md](models/README.md) — 模型文件说明与重训方式
* [data/README.md](data/README.md) — 目录内数据说明
