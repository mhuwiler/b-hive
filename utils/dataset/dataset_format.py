from enum import Enum


class DataFormatName(Enum):
    ROOT = "root"
    PARQUET = "parquet"

    @classmethod
    def from_value(cls, value):
        if isinstance(value, cls):
            return value
        return cls((value or cls.ROOT.value).lower())


def _get_field_root(events, key):
    """ROOT format: access fields directly."""
    return events[key]


def _get_field_parquet(events, key):
    """Parquet format: supports nested field access via underscore notation."""
    if key in events.fields:
        return events[key]

    if "_" in key:
        top_level, subfield = key.split("_", 1)
        if top_level in events.fields and hasattr(events[top_level], "fields") and subfield in events[top_level].fields:
            return events[top_level][subfield]

    return events[key]


# Registry mapping formats to their field-getter implementations
FIELD_GETTERS = {
    DataFormatName.ROOT: _get_field_root,
    DataFormatName.PARQUET: _get_field_parquet,
}


def resolve_data_format_from_events(events) -> DataFormatName:
    metadata = getattr(events, "metadata", {})
    if metadata.get("data_format"):
        return DataFormatName.from_value(metadata["data_format"])
    return DataFormatName.ROOT


def get_nested_field(events, key, data_format, feature_length):
    getter = FIELD_GETTERS.get(data_format, _get_field_root)
    return getter(events, key)


def build_eval_dict_for_format(events, data_format):
    eval_dict = {key: events[key] for key in events.fields}
    if data_format != DataFormatName.PARQUET:
        return eval_dict

    for field in events.fields:
        if hasattr(events[field], "fields"):
            for subfield in events[field].fields:
                eval_dict[f"{field}_{subfield}"] = events[field][subfield]
    return eval_dict
