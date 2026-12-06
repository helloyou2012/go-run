# data/

* `pages/1.jpg` ~ `pages/10.jpg` — 当前基准的 10 页棋书扫描页,共 168 张棋图;
* `truth/1_corrected.json` ~ `truth/10_corrected.json` — 人工确认后的权威真值。

真值 JSON 字段、坐标约定、人工修正与最终产出流程见
[docs/DATA.md](../docs/DATA.md)。

回归测试和算法基准都直接读取这里的文件:

```bash
uv run python tests/test_real_truth.py
uv run python tests/bench_algorithms.py
```
