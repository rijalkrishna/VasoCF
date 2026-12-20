"""Capped combined ICU medication and volume source."""

from google.cloud import bigquery

from ..utils import Config
from .measurement_source import MeasurementSource, Query, measurement_query

MEDICATIONS = MeasurementSource(
    "medication",
    "Medication",
    "features.medication_groups",
    (
        "stay_id",
        "itemid",
        "charttime",
        "storetime",
        "is_output",
        "drug",
        "endtime",
        "ongoing",
        "amount",
        "amountuom",
        "rate",
        "rateuom",
        "weight_kg",
    ),
    ("features.vasopressor_itemids",),
)


def medication_query(
    config: Config, candidates: Query, treatments: Query, body: str
) -> Query:
    """Bind co-medication labels alongside the cohort's pressor IDs."""
    names = [
        name for group in config.get(MEDICATIONS.item_key).values() for name in group
    ]
    params = [bigquery.ArrayQueryParameter("drug_names", "STRING", sorted(names))]
    return measurement_query(candidates, treatments, body, params)
