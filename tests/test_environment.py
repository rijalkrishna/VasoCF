"""Smoke tests for device selection and the configured project directories."""

from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest
import torch

from src.check_environment import check_environment
from src.utils import Config, create_directories
from src.utils.device import select_device


@pytest.fixture
def config() -> Config:
    """Load defaults without using local cloud configuration."""
    return Config(Path(__file__).resolve().parents[1] / "config_template.yaml")


def test_directories(
    config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both runs should preserve existing files and the complete structure."""
    monkeypatch.chdir(tmp_path)
    create_directories(config)
    (tmp_path / "data" / "marker").touch()
    create_directories(config)
    for name in ("data", "sql", "notebooks", "models", "results", "figures", "logs"):
        assert (tmp_path / name).is_dir()
    assert (tmp_path / "data" / "marker").is_file()


def test_real_cpu_pass(config: Config) -> None:
    """Run an actual gradient computation on CPU even when MPS is available."""
    config["runtime"]["device"] = "cpu"
    assert select_device(config, MagicMock()) == "cpu"


def test_mps_and_recovery(config: Config) -> None:
    """An MPS failure must trigger a separate CPU computation."""
    with patch.object(torch.backends.mps, "is_available", return_value=True), patch(
        "src.utils.device._smoke_test"
    ) as smoke:
        assert select_device(config, MagicMock()) == "mps"
        smoke.assert_called_once_with("mps")
        smoke.reset_mock()
        smoke.side_effect = [RuntimeError("Metal unavailable"), None]
        assert select_device(config, MagicMock()) == "cpu"
        assert smoke.call_args_list == [call("mps"), call("cpu")]


def test_require_mps(config: Config) -> None:
    """CPU fallback may pass the default check but cannot certify acceleration."""
    with patch("src.check_environment.import_module"), patch(
        "src.check_environment.select_device", return_value="cpu"
    ):
        assert check_environment(config, MagicMock())
        assert not check_environment(config, MagicMock(), require_mps=True)
