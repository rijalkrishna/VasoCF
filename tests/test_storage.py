"""Exercise private Parquet storage with synthetic records alone."""

from pathlib import Path

import pytest

from src.utils import Config
from src.utils.storage import write_parquet


def test_compressed_private_parquet(tmp_path: Path) -> None:
    """Round-trip two batches and preserve the last good file on empty output."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    config = Config(Path(__file__).resolve().parents[1] / "config_template.yaml")
    codec = config.get("storage.parquet_compression")
    path = tmp_path / "data" / "synthetic.parquet"
    batch = pa.record_batch([pa.array([1, 2])], names=["example"])
    assert write_parquet(iter([batch, batch]), path, codec) == 4
    assert path.stat().st_mode & 0o777 == 0o600
    assert pq.read_metadata(path).row_group(0).column(0).compression == codec.upper()
    with pytest.raises(ValueError):
        write_parquet(iter([]), path, codec)
    assert pq.read_table(path)["example"].to_pylist() == [1, 2, 1, 2]
    assert list(path.parent.iterdir()) == [path]
