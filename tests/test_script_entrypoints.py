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


def test_evaluate_script_entrypoint_can_show_help():
    result = subprocess.run(
        [sys.executable, "src/evaluate.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "Evaluate YOLO predictions" in result.stdout
