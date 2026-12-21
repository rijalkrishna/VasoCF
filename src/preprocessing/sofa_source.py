"""Chart evidence and published SOFA values for independent scoring checks."""

from google.cloud import bigquery

from ..utils import Config
from .measurement_source import MeasurementSource, Query, measurement_query

ORGANS = ("respiration", "coagulation", "liver", "cardiovascular", "cns", "renal")
INPUTS = (
    "pao2fio2ratio_novent",
    "pao2fio2ratio_vent",
    "rate_epinephrine",
    "rate_norepinephrine",
    "rate_dopamine",
    "rate_dobutamine",
    "meanbp_min",
    "gcs_min",
    "uo_24hr",
    "bilirubin_max",
    "creatinine_max",
    "platelet_min",
)
REFERENCE = (*INPUTS, *ORGANS, *(f"{name}_24hours" for name in ORGANS), "sofa_24hours")
CHART = ("stay_id", "charttime", "storetime", "itemid", "valuenum", "support")
SOFA = MeasurementSource(
    "sofa",
    "SOFA and ventilation",
    "sofa_features.chart",
    (*CHART, *REFERENCE),
    ("sofa_audit.gcs", "sofa_audit.chart_fio2"),
)


def chart_ids(config: Config) -> list[int]:
    """Return the configured GCS, device, mode, FiO2 and PEEP item IDs."""
    items = config.get(SOFA.item_key)
    return [
        *config.get("sofa_audit.gcs"),
        config.get("sofa_audit.chart_fio2"),
        *items["peep"],
        items["mode"],
        items["hamilton"],
        items["device"],
    ]


def sofa_query(
    config: Config, candidates: Query, treatments: Query, body: str
) -> Query:
    """Bind category and measurement IDs to the combined source SELECT."""
    items = config.get(SOFA.item_key)
    scalar = bigquery.ScalarQueryParameter
    params = [
        bigquery.ArrayQueryParameter("chart_ids", "INT64", chart_ids(config)),
        scalar("verbal", "INT64", config.get("sofa_audit.gcs")[1]),
        scalar("device", "INT64", items["device"]),
        scalar("vent_mode", "INT64", items["mode"]),
        scalar("hamilton", "INT64", items["hamilton"]),
    ]
    return measurement_query(candidates, treatments, body, params)
