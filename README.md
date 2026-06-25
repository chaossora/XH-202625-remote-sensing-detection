# 光学遥感目标检测比赛 Demo

这个仓库把 `比赛评分方案-V1.5.pdf` 和 `数据集.zip` 包装成一个可跑通的端到端 demo：准备数据、切分验证集、训练轻量 YOLO、推理、按题面规则评测、输出可视化图片。

## 快速开始

```powershell
python -m pip install -r requirements.txt
python src/prepare_data.py --config configs/demo.yaml
python src/train.py --config configs/demo.yaml
python src/infer.py --config configs/demo.yaml
python src/evaluate.py --config configs/demo.yaml
python src/visualize.py --config configs/demo.yaml
```

首次验证流程可先只运行：

```powershell
python src/prepare_data.py --config configs/demo.yaml
pytest -q
```

## 输出

- `outputs/splits/train.txt` 和 `outputs/splits/val.txt`: 固定随机种子生成的数据列表。
- `outputs/dataset_demo.yaml`: 给 Ultralytics 使用的派生数据集配置。
- `outputs/predictions/*.txt`: 推理结果，格式为 `class x_center y_center width height confidence`。
- `outputs/metrics/metrics.json` 和 `outputs/metrics/metrics.csv`: TP、FP、FN、Recall、FDR 指标。
- `outputs/visualizations/*.jpg`: 叠加真值框和预测框的样例图。

## 说明

当前版本是 smoke demo，不承诺达到比赛门槛。评分文档中的车辆 IoU 阈值按 0.35，其它目标按 0.50；类别分组依据 `dataset.yaml` 的类别名推断。
