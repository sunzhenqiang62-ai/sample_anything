# Template Object Matcher

基于 **DINOv2** 的模板匹配工具：给定一张大图和一张模板小图（exemplar），在大图中找出所有与模板相似的物体区域，输出带检测框的图片和 JSON 坐标。

## 原理

1. 使用 DINOv2 提取大图与模板图的 patch 级特征
2. 在特征图上做归一化互相关（等价于滑动窗口余弦相似度）
3. 局部峰值筛选 + NMS 去重，映射回原图坐标

## 安装

```bash
cd template_object_matcher

# 建议先安装 PyTorch（按你的 CUDA 版本选择，见 https://pytorch.org）
pip install torch torchvision

# 安装本项目
pip install -e .
```

或仅安装依赖：

```bash
pip install -r requirements.txt
pip install -e .
```

首次运行会自动通过 `torch.hub` 下载 DINOv2 权重。

## 用法

### CLI

```bash
template-match --image path/to/large.jpg --template path/to/crop.jpg
```

常用参数：

| 参数 | 说明 | 默认 |
|------|------|------|
| `--image`, `-i` | 大图路径 | 必填 |
| `--template`, `-t` | 模板小图路径 | 必填 |
| `--output`, `-o` | 输出带框图路径 | `<image>_matched.jpg` |
| `--json` | 输出 JSON 路径 | `<image>_matched.json` |
| `--model` | DINOv2 规模：`vits`/`vitb`/`vitl`/`vitg` | `vitb` |
| `--threshold` | 相似度阈值 (0~1) | `0.55` |
| `--nms-iou` | NMS IoU 阈值 | `0.35` |
| `--max-size` | 大图最长边缩放上限 | `2048` |
| `--device` | `cuda` / `cpu` | 自动 |
| `--top-k` | 最多保留检测框数 | `200` |

也可直接运行：

```bash
python run.py -i large.jpg -t crop.jpg --model vits --threshold 0.5 --device cpu
```

### Web UI

交互式界面：上传大图与模板小图，调整阈值/模型/设备等参数，查看带框结果与检测数量。

```bash
pip install -e .
python app.py
```

或：

```bash
template-match-ui
```

默认地址：<http://127.0.0.1:7860>。可选参数：`--host`、`--port`、`--share`（生成公网链接）。

### Python API

```python
from template_matcher import DINOv2TemplateMatcher

matcher = DINOv2TemplateMatcher(model_name="vitb", max_size=2048)
detections = matcher.detect("large.jpg", "crop.jpg", threshold=0.55)
matcher.draw_detections("large.jpg", detections, "output.jpg")
matcher.save_json(detections, "output.json")
```

## 输出 JSON 格式

```json
{
  "count": 3,
  "detections": [
    {"x1": 100, "y1": 200, "x2": 180, "y2": 280, "score": 0.87},
    ...
  ]
}
```

## 示例与测试

生成合成测试图并运行 smoke test：

```bash
python examples/generate_synthetic.py
python examples/smoke_test.py
```

`generate_synthetic.py` 会在 `examples/output/` 下生成大图、模板图及 ground-truth 坐标；`smoke_test.py` 会跑完整匹配流程并校验是否检测到预期目标。

## 项目结构

```
template_object_matcher/
├── README.md
├── requirements.txt
├── pyproject.toml
├── app.py                  # Web UI 入口
├── run.py
├── src/template_matcher/
│   ├── __init__.py
│   ├── dinov2_matcher.py   # 核心 DINOv2 匹配
│   ├── nms.py              # NMS
│   ├── visualize.py        # 可视化
│   ├── cli.py              # 命令行入口
│   └── ui.py               # Gradio Web UI
└── examples/
    ├── generate_synthetic.py
    └── smoke_test.py
```

## 提示

- 模板应来自大图中的真实目标裁剪，尺寸不宜超过大图
- 阈值 `--threshold` 越高越严格，漏检增多；可先试 `0.45~0.65`
- 超大图（如显微镜 TIFF）会自动分块匹配，避免整图缩放到 2048 后模板比例失真
- `--max-size` 控制分块边长（大图）或缩放上限（中小图）；默认 2048 通常即可
- 分块匹配时相似度分数往往低于 0.55，可尝试 `--threshold 0.20`～`0.30`
- `vits` 最快，`vitl`/`vitg` 更准但更慢
