# Train Stratified Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ensure both train and validation splits contain the required competition groups when available, and add a reusable baseline config for longer runs.

**Architecture:** Extend the existing data-preparation path instead of adding a second splitter. `src.config` owns config validation/loading, `src.prepare_data` owns deterministic split construction and split summaries, YAML files provide smoke/baseline profiles, and README documents the workflow.

**Tech Stack:** Python 3, pytest, PyYAML, existing YOLO/Ultralytics config conventions.

---

## File Structure

- Modify `src/config.py`: add `min_train_instances_per_group` to `DemoConfig`, required config keys, and `load_config`.
- Modify `src/prepare_data.py`: change `create_stratified_split` so validation minimums are selected first, training minimums are selected from the remaining pool second, then both splits are filled to their limits without overlap.
- Modify `configs/demo.yaml`: add `min_train_instances_per_group: 3` while keeping the smoke run small.
- Create `configs/baseline.yaml`: larger profile for a more meaningful baseline run.
- Modify `tests/test_config.py`: cover the new config key and prove baseline config loads.
- Modify `tests/test_prepare_data.py`: cover train and validation stratification together.
- Modify `README.md`: document demo vs baseline usage and updated split guarantee.

## Task 1: Config Field And Baseline Profile

**Files:**
- Modify: `tests/test_config.py`
- Modify: `src/config.py`
- Modify: `configs/demo.yaml`
- Create: `configs/baseline.yaml`

- [ ] **Step 1: Write the failing config tests**

Edit `tests/test_config.py` so `test_load_config_resolves_relative_paths` includes the new key in the temporary YAML and asserts it:

```python
"min_val_instances_per_group: 3",
"min_train_instances_per_group: 2",
"thresholds: [0.001, 0.01, 0.1]",
```

```python
assert config.min_val_instances_per_group == 3
assert config.min_train_instances_per_group == 2
assert config.thresholds == [0.001, 0.01, 0.1]
```

Add a second test in the same file:

```python
def test_baseline_config_loads():
    config = load_config("configs/baseline.yaml")

    assert config.train_limit == 1200
    assert config.val_limit == 240
    assert config.epochs == 20
    assert config.batch == 8
    assert config.imgsz == 640
    assert config.conf == 0.001
    assert config.split_strategy == "stratified_groups"
    assert config.required_val_groups == ["ship", "aircraft", "vehicle"]
    assert config.min_val_instances_per_group == 3
    assert config.min_train_instances_per_group == 3
```

- [ ] **Step 2: Run the focused config tests and confirm they fail**

Run:

```powershell
python -m pytest tests/test_config.py -q
```

Expected: FAIL because `DemoConfig` does not yet define `min_train_instances_per_group` and `configs/baseline.yaml` does not exist.

- [ ] **Step 3: Add `min_train_instances_per_group` to config loading**

In `src/config.py`, add the field after `min_val_instances_per_group`:

```python
    min_val_instances_per_group: int
    min_train_instances_per_group: int
    thresholds: list[float]
```

Add the key to `required` after `"min_val_instances_per_group"`:

```python
        "min_val_instances_per_group",
        "min_train_instances_per_group",
        "thresholds",
```

Add the loaded value after `min_val_instances_per_group`:

```python
        min_val_instances_per_group=int(data["min_val_instances_per_group"]),
        min_train_instances_per_group=int(data["min_train_instances_per_group"]),
        thresholds=[float(threshold) for threshold in data["thresholds"]],
```

- [ ] **Step 4: Update `configs/demo.yaml`**

Add the training minimum after the validation minimum:

```yaml
min_val_instances_per_group: 3
min_train_instances_per_group: 3
thresholds: [0.001, 0.005, 0.01, 0.05, 0.1, 0.25]
```

- [ ] **Step 5: Create `configs/baseline.yaml`**

Create the file with:

```yaml
zip_path: 数据集.zip
data_dir: data
outputs_dir: outputs
seed: 20260625
train_limit: 1200
val_limit: 240
val_ratio: 0.18
model: yolov8n.pt
imgsz: 640
epochs: 20
batch: 8
device: cpu
conf: 0.001
visualize_limit: 24
split_strategy: stratified_groups
required_val_groups: [ship, aircraft, vehicle]
min_val_instances_per_group: 3
min_train_instances_per_group: 3
thresholds: [0.001, 0.005, 0.01, 0.05, 0.1, 0.25]
class_groups:
  ship: [0, 1, 2, 3]
  aircraft: [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
  vehicle: [24]
```

- [ ] **Step 6: Run focused config tests and confirm they pass**

Run:

```powershell
python -m pytest tests/test_config.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit config work**

Run:

```powershell
git add tests/test_config.py src/config.py configs/demo.yaml configs/baseline.yaml
git commit -m "feat: add baseline config profile"
```

## Task 2: Train And Validation Stratified Split

**Files:**
- Modify: `tests/test_prepare_data.py`
- Modify: `src/prepare_data.py`

- [ ] **Step 1: Write the failing split test**

Replace `test_create_stratified_split_includes_required_groups` with:

```python
def test_create_stratified_split_includes_required_groups_in_train_and_val(tmp_path: Path):
    pairs = [
        _pair_with_label(tmp_path, "ship_1", 0),
        _pair_with_label(tmp_path, "ship_2", 2),
        _pair_with_label(tmp_path, "aircraft_1", 4),
        _pair_with_label(tmp_path, "aircraft_2", 5),
        _pair_with_label(tmp_path, "vehicle_1", 24),
        _pair_with_label(tmp_path, "vehicle_2", 24),
        _pair_with_label(tmp_path, "aircraft_3", 6),
        _pair_with_label(tmp_path, "ship_3", 3),
        _pair_with_label(tmp_path, "vehicle_3", 24),
    ]

    split = create_stratified_split(
        pairs,
        seed=11,
        train_limit=3,
        val_limit=3,
        required_groups=["ship", "aircraft", "vehicle"],
        min_val_instances_per_group=1,
        min_train_instances_per_group=1,
    )

    assert competition_group_counts(split.val)["ship"] >= 1
    assert competition_group_counts(split.val)["aircraft"] >= 1
    assert competition_group_counts(split.val)["vehicle"] >= 1
    assert competition_group_counts(split.train)["ship"] >= 1
    assert competition_group_counts(split.train)["aircraft"] >= 1
    assert competition_group_counts(split.train)["vehicle"] >= 1
    assert len(split.val) == 3
    assert len(split.train) == 3
    assert {pair.image for pair in split.train}.isdisjoint({pair.image for pair in split.val})
```

- [ ] **Step 2: Run the focused split test and confirm it fails**

Run:

```powershell
python -m pytest tests/test_prepare_data.py::test_create_stratified_split_includes_required_groups_in_train_and_val -q
```

Expected: FAIL because `create_stratified_split` does not accept `min_val_instances_per_group` or `min_train_instances_per_group`.

- [ ] **Step 3: Update `create_stratified_split` signature and logic**

In `src/prepare_data.py`, replace the current `create_stratified_split` function with:

```python
def create_stratified_split(
    pairs: list[ImageLabelPair],
    seed: int,
    train_limit: int,
    val_limit: int,
    required_groups: list[str],
    min_val_instances_per_group: int,
    min_train_instances_per_group: int,
) -> Split:
    if not pairs:
        raise ValueError("Cannot split an empty dataset")
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    used_keys: set[Path] = set()
    val: list[ImageLabelPair] = []
    train: list[ImageLabelPair] = []

    def add_pair(target: list[ImageLabelPair], pair: ImageLabelPair, limit: int) -> bool:
        if pair.image in used_keys:
            return False
        if len(target) >= limit:
            return False
        target.append(pair)
        used_keys.add(pair.image)
        return True

    def add_group_minimum(target: list[ImageLabelPair], limit: int, minimum: int) -> None:
        for group in required_groups:
            while competition_group_counts(target).get(group, 0) < minimum:
                candidate = next(
                    (
                        pair
                        for pair in shuffled
                        if pair.image not in used_keys and group in groups_for_pair(pair)
                    ),
                    None,
                )
                if candidate is None:
                    break
                if not add_pair(target, candidate, limit):
                    break

    add_group_minimum(val, val_limit, min_val_instances_per_group)
    add_group_minimum(train, train_limit, min_train_instances_per_group)

    for pair in shuffled:
        if len(val) >= val_limit:
            break
        add_pair(val, pair, val_limit)

    if not val:
        raise ValueError("Validation split would be empty")

    for pair in shuffled:
        if len(train) >= train_limit:
            break
        add_pair(train, pair, train_limit)

    if not train:
        raise ValueError("Training split would be empty")
    return Split(train=sorted(train), val=sorted(val))
```

- [ ] **Step 4: Update `create_configured_split` call site**

In `src/prepare_data.py`, update the stratified call:

```python
        return create_stratified_split(
            pairs,
            seed=config.seed,
            train_limit=config.train_limit,
            val_limit=config.val_limit,
            required_groups=config.required_val_groups,
            min_val_instances_per_group=config.min_val_instances_per_group,
            min_train_instances_per_group=config.min_train_instances_per_group,
        )
```

- [ ] **Step 5: Run focused prepare-data tests**

Run:

```powershell
python -m pytest tests/test_prepare_data.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit split work**

Run:

```powershell
git add tests/test_prepare_data.py src/prepare_data.py
git commit -m "feat: stratify train and validation splits"
```

## Task 3: README Workflow Update

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update README config instructions**

In `README.md`, add a short section after "快速开始":

```markdown
## 配置选择

- `configs/demo.yaml`: 快速 smoke demo，训练 1 个 epoch，用于确认数据准备、训练、推理、评测、阈值搜索和可视化都能跑通。
- `configs/baseline.yaml`: 更大的 baseline 配置，默认训练 20 个 epoch、训练集 1200 张、验证集 240 张，适合在确认流程无误后运行。

两个配置都会使用 `split_strategy: stratified_groups`，并尽量保证 train/val 中都包含 `ship`、`aircraft`、`vehicle` 三个比赛分组。
```

Update the smoke result bullet from:

```markdown
- Demo split：训练 320 张，验证 80 张；验证集分层统计为 ship=59、aircraft=305、vehicle=6。
```

to:

```markdown
- Demo split：训练 320 张，验证 80 张；train/val 都会尽量包含 ship、aircraft、vehicle 三个比赛分组。
```

Update the unit test count later after the full test run if it changes.

- [ ] **Step 2: Review README wording**

Run:

```powershell
Get-Content -Raw README.md
```

Expected: README mentions both config files and does not claim new model metrics before rerunning training.

- [ ] **Step 3: Commit docs work**

Run:

```powershell
git add README.md
git commit -m "docs: document baseline config"
```

## Task 4: End-To-End Verification

**Files:**
- No source edits expected.
- Read generated: `outputs/splits/summary.json`

- [ ] **Step 1: Run the full unit test suite**

Run:

```powershell
python -m pytest -q
```

Expected: all tests pass.

- [ ] **Step 2: Verify demo split**

Run:

```powershell
python src/prepare_data.py --config configs/demo.yaml
```

Expected: command exits 0 and prints `train=320 val=80`.

Then run:

```powershell
python -c "import json; s=json.load(open('outputs/splits/summary.json', encoding='utf-8')); print(s['train_group_counts']); print(s['val_group_counts'])"
```

Expected: both printed dictionaries have nonzero values for `ship`, `aircraft`, and `vehicle`.

- [ ] **Step 3: Verify baseline split**

Run:

```powershell
python src/prepare_data.py --config configs/baseline.yaml
```

Expected: command exits 0 and prints `train=1200 val=240`.

Then run:

```powershell
python -c "import json; s=json.load(open('outputs/splits/summary.json', encoding='utf-8')); print(s['train_group_counts']); print(s['val_group_counts'])"
```

Expected: both printed dictionaries have nonzero values for `ship`, `aircraft`, and `vehicle`.

- [ ] **Step 4: Leave outputs in demo state**

Run:

```powershell
python src/prepare_data.py --config configs/demo.yaml
```

Expected: command exits 0 and leaves `outputs/dataset_demo.yaml`, `outputs/splits/train.txt`, `outputs/splits/val.txt`, and `outputs/splits/summary.json` matching the demo profile.

- [ ] **Step 5: Commit any final README count adjustment if needed**

If the full pytest count changed and README was updated, run:

```powershell
git add README.md
git commit -m "docs: update smoke verification notes"
```

If README already matches, skip this commit.

## Self-Review

- Spec coverage: Task 1 adds the new config key and baseline profile; Task 2 changes the splitter so train and val both get required groups from disjoint pools; Task 3 documents demo versus baseline; Task 4 verifies tests and real dataset split summaries.
- Placeholder scan: no red-flag placeholders remain; all code-edit steps include exact snippets.
- Type consistency: the config field is consistently named `min_train_instances_per_group`; the splitter parameters are `min_val_instances_per_group` and `min_train_instances_per_group`; `create_configured_split` passes values from `DemoConfig`.
