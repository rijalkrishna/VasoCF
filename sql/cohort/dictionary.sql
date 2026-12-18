SELECT itemid, label, linksto
FROM {icu.d_items}
WHERE itemid IN UNNEST(@item_ids)
