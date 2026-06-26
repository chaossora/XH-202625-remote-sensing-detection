import subprocess
import sys


def test_prepare_data_script_entrypoint_can_show_help():
    result = subprocess.run(
        [sys.executable, "src/prepare_data.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "Prepare demo train/validation splits" in result.stdout


def test_prepare_vehicle_boost_script_entrypoint_can_show_help():
    result = subprocess.run(
        [sys.executable, "src/prepare_vehicle_boost.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "Prepare vehicle-boosted training split" in result.stdout


def test_evaluate_script_entrypoint_can_show_help():
    result = subprocess.run(
        [sys.executable, "src/evaluate.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "Evaluate YOLO predictions" in result.stdout


def test_train_script_entrypoint_can_show_help():
    result = subprocess.run(
        [sys.executable, "src/train.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "Train a lightweight YOLO demo model" in result.stdout


def test_infer_script_entrypoint_can_show_help():
    result = subprocess.run(
        [sys.executable, "src/infer.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "Run YOLO inference for the demo validation split" in result.stdout


def test_visualize_script_entrypoint_can_show_help():
    result = subprocess.run(
        [sys.executable, "src/visualize.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "Visualize validation detections" in result.stdout


def test_search_thresholds_script_entrypoint_can_show_help():
    result = subprocess.run(
        [sys.executable, "src/search_thresholds.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "Search confidence thresholds" in result.stdout


def test_compare_experiments_script_entrypoint_can_show_help():
    result = subprocess.run(
        [sys.executable, "src/compare_experiments.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "Compare baseline and vehicle boost experiment metrics" in result.stdout
