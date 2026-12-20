"""Hospital laboratory parameters and private specimen-level download."""

from google.cloud import bigquery

from ..utils import Config
from .measurement_source import BASE_FIELDS, MeasurementSource, Query, measurement_query

LABS = MeasurementSource(
    "lab",
    "Laboratory",
    "features.lab_itemids",
    (*BASE_FIELDS, "valueuom", "specimen_id", "is_arterial"),
)


def lab_query(config: Config, candidates: Query, treatments: Query, body: str) -> Query:
    """Bind lab measurements and the specimen annotation to the cohort query."""
    ids = config.get(LABS.item_key)
    params = [
        bigquery.ArrayQueryParameter("lab_ids", "INT64", list(ids.values())),
        bigquery.ScalarQueryParameter("specimen_itemid", "INT64", ids["specimen"]),
    ]
    return measurement_query(candidates, treatments, body, params)
