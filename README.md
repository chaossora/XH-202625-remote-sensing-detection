# 光学遥感目标检测比赛 Demo

这个仓库把 `比赛评分方案-V1.5.pdf` 和 `数据集.zip` 包装成一个可跑通的端到端 demo：准备数据、切分验证集、训练轻量 YOLO、推理、按题面规则评测、输出可视化图片。

## 快速开始

```powershell
python -m pip install -r requirements.txt
python src/prepare_data.py --config configs/demo.yaml
python src/train.py --config configs/demo.yaml
python src/infer.py --config configs/demo.yaml
python src/evaluate.py --config configs/demo.yaml
python src/search_thresholds.py --config configs/demo.yaml
python src/search_group_thresholds.py --config configs/demo.yaml
python src/export_vehicle_diagnostics.py --config configs/demo.yaml
python src/visualize.py --config configs/demo.yaml
```

首次验证流程可先只运行：

```powershell
python src/prepare_data.py --config configs/demo.yaml
pytest -q
```

## 配置选择

- `configs/demo.yaml`: 快速 smoke demo，训练 1 个 epoch，用于确认数据准备、训练、推理、评测、阈值搜索和可视化都能跑通。
- `configs/baseline.yaml`: 更大的 baseline 配置，默认训练 20 个 epoch、训练集 1200 张、验证集 240 张，适合在确认流程无误后运行。

两个配置都会使用 `split_strategy: stratified_groups`，并尽量保证 train/val 中都包含 `ship`、`aircraft`、`vehicle` 三个比赛分组。

## 输出

- `outputs/splits/train.txt` 和 `outputs/splits/val.txt`: 固定随机种子生成的数据列表。
- `outputs/dataset_demo.yaml`: 给 Ultralytics 使用的派生数据集配置。
- `outputs/predictions/*.txt`: 推理结果，格式为 `class x_center y_center width height confidence`。
- `outputs/metrics/metrics.json` 和 `outputs/metrics/metrics.csv`: TP、FP、FN、Recall、FDR 指标。
- `outputs/metrics/threshold_search.json` 和 `outputs/metrics/threshold_search.csv`: 多个置信度阈值下的评测结果。
- `outputs/metrics/group_threshold_search.json` 和 `outputs/metrics/group_threshold_search.csv`: 分组置信度阈值组合搜索结果。
- `outputs/diagnostics/vehicle/`: 车辆 TP、FP、FN 诊断图片和 `manifest.csv/json`。
- `outputs/visualizations/*.jpg`: 叠加真值框和预测框的样例图。

## 阈值搜索

`src/search_thresholds.py` 会复用当前 `outputs/predictions/`，按 `configs/demo.yaml` 里的 `thresholds` 扫描置信度阈值，并输出 `outputs/metrics/threshold_search.csv/json`。推理前建议保持较低 `conf`，这样阈值搜索有足够候选框可过滤。

## 分组阈值搜索

`src/search_group_thresholds.py` 会复用当前 `outputs/predictions/`，分别枚举 `ship`、`aircraft`、`vehicle` 的置信度阈值组合，并输出 `outputs/metrics/group_threshold_search.csv/json`。这个步骤不重新训练、不重新推理，适合在 baseline 训练后快速寻找更好的 Recall/FDR 折中。

## 车辆诊断导出

`src/export_vehicle_diagnostics.py` 会复用当前验证集、预测文件和 `group_threshold_search.json` 的 top row 阈值，导出车辆 true positive、false positive、false negative 的带框样例图，并写出 `outputs/diagnostics/vehicle/manifest.csv/json`。这个步骤不重新训练、不重新推理，适合分析 vehicle 召回低和误检高的原因。

## 本机 Smoke 结果

已在 CPU 上跑通过一轮小规模 demo：

- 单元测试：`36 passed`。
- 数据准备：4481 张图、4481 个标签文件、20933 个标注框。
- Demo split：训练 320 张，验证 80 张；train/val 都会尽量包含 ship、aircraft、vehicle 三个比赛分组。
- 训练：`yolov8n.pt`，1 epoch，权重输出到 `runs/detect/demo/weights/best.pt`。
- 推理：80 个预测文件，其中 17 个非空，共 46 个预测框。
- 评测：Overall TP=44、FP=2、FN=326、Recall=0.1189、FDR=0.0435。
- 阈值搜索：已输出 `threshold_search.csv/json`，当前 0.001 阈值效果最好，其它配置阈值因预测框被过滤后 Recall 为 0。
- 可视化：`outputs/visualizations/` 下输出 12 张样例图。

## 说明

当前版本是 smoke demo，不承诺达到比赛门槛。`configs/demo.yaml` 中的 `conf: 0.001` 是为了让 1 epoch 调试模型输出可观察的预测框；正式训练或提交时应重新调参。评分文档中的车辆 IoU 阈值按 0.35，其它目标按 0.50；类别分组依据 `dataset.yaml` 的类别名推断。
