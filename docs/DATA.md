# 数据、真值与人工修正流程

## 目录

```
data/
├── pages/                     # 原始输入:棋书扫描页
│   ├── 1.jpg
│   ├── 2.jpg
│   ├── …
│   ├── 9.jpg
│   └── 10.jpg
└── truth/                     # 人工确认后的权威真值
    ├── 1_corrected.json
    ├── 2_corrected.json
    ├── …
    ├── 9_corrected.json
    └── 10_corrected.json
```

`data/pages/1.jpg`~`10.jpg` 是当前基准使用的 10 页棋书习题页(共 168 张棋图)。
`data/truth` 中的人工修正结果是所有回归测试和算法对比的真值来源。

## 真值 JSON 格式

```json
{
  "diagrams": [
    {
      "index": 1,
      "size": [10, 10],
      "bbox": [19, 6, 211, 208],
      "black": ["B10", "D10", "B9"],
      "white": ["E10", "G10", "A9"],
      "black_count": 3,
      "white_count": 3,
      "matrix": [[0, 0, 1, 0, 2, 0, 0, 0, 0, 0]],
      "sgf": "(;GM[1]FF[4]CA[UTF-8]SZ[10]AB[ba][da]...)"
    }
  ]
}
```

字段说明:

| 字段 | 含义 |
|---|---|
| `index` | 页内棋图编号,从 1 开始,按阅读顺序 |
| `size` | `[nx, ny]`,列数 × 行数;局部棋图可为矩形 |
| `bbox` | 棋图在整页图片中的像素框 `[x, y, w, h]` |
| `matrix` | `ny` 行 × `nx` 列;`0=空`、`1=黑`、`2=白`,行从上到下 |
| `black` / `white` | 围棋坐标(列跳过 I,行从下往上) |
| `sgf` | 摆子格式 SGF(`AB` / `AW`) |

`size`、`matrix`、`black`/`white`、`sgf` 必须彼此一致;测试会校验
`matrix.shape == (size[1], size[0])` 且取值只能是 0/1/2。

## 人工修正流程

### 方式 A:交互式 Web 工具(推荐,可上传任意图片)

```bash
uv run python scripts/edit_server.py
# 默认监听 http://127.0.0.1:8765/ 并自动打开浏览器
```

1. 点击"选择图片"或拖拽图片到页面;
2. 如果已有修正结果,点"加载修正 JSON"选择 `N_corrected.json`,会保留修正矩阵并继续编辑;
   可选手动路数提示(9/13/19),默认自动;
3. 选择「识别方案」:小 CNN(默认)/岭回归/环形阈值/对角线阈值/ResNet18/融合;
   切换后点"开始识别"整页重识别,或对单张图点"重新分类";
   > ResNet18 / 融合需要 torch,用 `.venv-torch/bin/python scripts/edit_server.py` 启动服务;
   > 默认 `uv run python` 环境支持前四种纯 numpy 方案。
4. 逐图修正:点击交叉点循环 `空→黑→白`,Shift+点击切换白子,右键清空;
   `+上行 / +左列` 等按钮补漏行漏列;格线不齐时用「格线」`← → ↑ ↓` 微调
   (Shift 每次 5px),「缩小 / 放大」调整间距(Shift 每次 5%),「重置」恢复自动结果;
   整体偏移/尺度不对时点「自动对齐」(按黑子中心重拟合再分类);
   若自动对齐落在一格外,用「整格← → ↑ ↓」整格平移并重新分类;
   手动调好格线后点「重新分类」按当前格线重新识别;
5. 点"导出修正 JSON",得到 `<图片名>_corrected.json`;单图也可"导出 SGF";
   > 识别会自动去掉落在棋图框外的首/末行或列(相邻棋图线/装饰外框),以及框外空白行/列,
   > 避免“多一行/一列”的偏移;需要时用 `+行/+列` 补回。初始棋子数明显偏少,或石心到
   > 格线残差较大(相位/轻微尺度偏差)时,还会自动按棋子中心重拟合格线并重新分类。
   > 该逻辑已合并进核心流水线,命令行/基准同样生效。
6. 把 JSON 放回 `data/truth/`,执行最终产出:

```bash
uv run python scripts/finalize.py
uv run python scripts/verify.py
uv run python tests/test_real_truth.py
```

选项:

```bash
uv run python scripts/edit_server.py --port 9000 --no-browser
# 需要 ResNet18 / 融合:
.venv-torch/bin/python scripts/edit_server.py --port 9000 --no-browser
```

图片只在本地内存中处理,服务默认只绑定 `127.0.0.1`。

### 方式 B:批量生成静态修正页

适合一次性核对固定的 10 页基准数据:

```bash
uv run python scripts/make_edit.py
# 浏览器打开 out/edit_1.html ~ out/edit_10.html,修正后导出 JSON
```

`make_edit.py` 也接受显式路径:

```bash
uv run python scripts/make_edit.py data/pages/1.jpg path/to/other.jpg
```

## 输出目录 `out/`

| 文件 | 说明 |
|---|---|
| `edit_<页>.html` | 交互修正页(内嵌棋图 base64,可离线打开) |
| `<页>.debug.png` | 自动识别叠加图:红圈黑、蓝圈白、绿框棋图边界 |
| `verify_<页>.png` | 每个棋图"原图 / 按识别结果重绘"并排核对图 |
| `final_<页>.json` | 以人工真值为准的最终坐标矩阵 |
| `final_<页>_<图号>.sgf` | 每张棋图一个 SGF |
| `<页>.json` / `<页>_<图号>.sgf` | CLI `--json` / `--sgf` 直接导出的自动识别结果 |

`out/` 是生成目录,可以删除后重新生成。

## 训练数据的使用方式

训练脚本不直接使用 `matrix` 里所有交点,而是:

1. 对页面跑一次自动识别,取自动格点;
2. 只保留自动识别矩阵与真值 `matrix` 尺寸一致的棋图,避免格点与标签错位;
3. 按真值矩阵取每个交点的补丁作为训练样本。

核心流水线现在尺寸判对 **162/168**,因此 162 张棋图进入训练集;其余 6 张尺寸
未对齐的棋图会被训练脚本自动跳过,避免格点与标签错配。详见
[ALGORITHMS.md](ALGORITHMS.md)。

## `experiments/`

YOLO 实验生成的数据和训练产物:

```
experiments/
├── yolo_data/       # train_yolo.py 生成的合成检测数据集
├── yolo_real/       # train_yolo_ft.py 生成的真实页域适配数据
└── runs/            # Ultralytics 训练输出(stones / ft_1..ft_4)
```

这些目录可随时删除并由对应训练脚本重新生成;默认识别流程不依赖它们。
