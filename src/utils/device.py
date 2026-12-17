"""Select and smoke-test a local PyTorch device."""

from .config import Config
from .logging_utils import ExperimentLogger


def select_device(config: Config, logger: ExperimentLogger) -> str:
    """Test a small forward and backward pass, falling back to CPU on MPS failure."""
    import torch

    mps = torch.backends.mps
    available = mps.is_available()
    logger.info(f"PyTorch MPS built={mps.is_built()}, available={available}.")
    if config.get("runtime.device") != "cpu" and available:
        try:
            _smoke_test("mps")
            return "mps"
        except RuntimeError:
            logger.warning("MPS computation failed. Falling back to CPU.")
    _smoke_test("cpu")
    return "cpu"


def _smoke_test(device: str) -> None:
    import torch

    x = torch.ones(2, device=device, requires_grad=True)
    x.square().sum().backward()
    if x.grad is None or not torch.all(x.grad == 2).item():
        raise RuntimeError("Unexpected PyTorch gradient.")
