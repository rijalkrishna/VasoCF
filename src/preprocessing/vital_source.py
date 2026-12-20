"""MIMIC-IV chart event parameters and private vital sign source."""

from google.cloud import bigquery

from ..utils import Config
from .measurement_source import BASE_FIELDS, MeasurementSource, Query, measurement_query

VITALS = MeasurementSource(
    "vital", "Vital signs", "features.vital_sign_itemids", BASE_FIELDS
)
vital_events_path = VITALS.path
vital_batches = VITALS.batches
extract_vital_events = VITALS.extract


def vital_query(
    config: Config, candidates: Query, treatments: Query, body: str
) -> Query:
    """Bind the configured vital sign item IDs to the index-stay query."""
    ids = [item for group in config.get(VITALS.item_key).values() for item in group]
    param = bigquery.ArrayQueryParameter("vital_ids", "INT64", ids)
    return measurement_query(candidates, treatments, body, [param])
