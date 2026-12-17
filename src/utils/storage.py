"""Private, incremental local storage for BigQuery results."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Iterable, Iterator

if TYPE_CHECKING:
    import pyarrow as pa


@contextmanager
def private_output(path: Path) -> Iterator[Path]:
    """Publish an owner-only file atomically after its writer succeeds."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        yield pending
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def write_parquet(
    batches: Iterable[pa.RecordBatch], path: Path, compression: str
) -> int:
    """Stream Arrow batches to Parquet without materializing a full extract.

    Args:
        batches: Arrow record batches, e.g. BigQuery RowIterator.to_arrow_iterable().
        path: Local output in the configured private data directory.
        compression: Codec from storage.parquet_compression.

    Returns:
        Number of rows written. Empty results leave any previous file untouched.
    """
    from pyarrow.parquet import ParquetWriter

    count = 0
    with private_output(path) as pending, ExitStack() as stack:
        writer = None
        for batch in batches:
            if not batch.num_rows:
                continue
            if writer is None:
                writer = stack.enter_context(
                    ParquetWriter(pending, batch.schema, compression=compression)
                )
            writer.write_batch(batch)
            count += batch.num_rows
        if count == 0:
            raise ValueError("No records to save.")
    return count
