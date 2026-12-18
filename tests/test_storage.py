"""Exercise private Parquet storage using the configured release metadata."""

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
    path = tmp_path / "data" / "release.parquet"
    build = config.expected_derived_build()
    table = pa.table({"attribute": list(build), "value": list(build.values())})
    assert write_parquet(table.to_batches(max_chunksize=2), path, codec) == len(build)
    assert path.stat().st_mode & 0o777 == 0o600
    assert pq.read_metadata(path).row_group(0).column(0).compression == codec.upper()
    with pytest.raises(ValueError):
        write_parquet(iter([]), path, codec)
    assert pq.read_table(path).equals(table)
    assert list(path.parent.iterdir()) == [path]
