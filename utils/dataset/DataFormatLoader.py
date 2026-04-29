from dataclasses import dataclass
from typing import Callable, Dict, List
import awkward as ak
from coffea import processor
from coffea.nanoevents import BaseSchema

from utils.dataset.dataset_format import DataFormatName


@dataclass(frozen=True)
class DataFormatHandler:
    name: DataFormatName
    extension: str
    run: Callable[..., Dict]


def _validate_format_matches_samples(samples: Dict[str, List[str]], extension: str) -> None:
    mismatches = []
    for file_list in samples.values():
        for file_path in file_list:
            if not file_path.lower().endswith(extension):
                mismatches.append(file_path)
                if len(mismatches) >= 3:
                    break
        if len(mismatches) >= 3:
            break

    if mismatches:
        raise ValueError(
            "Configured data_format does not match all input files. "
            f"Expected '*{extension}' files, but got e.g. {mismatches}."
        )


def _run_root_processing(
    samples: Dict[str, List[str]],
    processor_instance,
    coffea_worker: int,
    chunk_size: int,
    debug: bool,
    treename: str,
    **_,
):
    if not treename:
        raise ValueError("'treename' must be set in the config when data_format is 'root'.")

    futures_run = processor.Runner(
        executor=processor.FuturesExecutor(compression=None, workers=coffea_worker),
        schema=BaseSchema,
        chunksize=chunk_size // 20,
        maxchunks=None if not debug else 20,
    )

    return futures_run(
        samples,
        treename=treename,
        processor_instance=processor_instance,
    )


def _run_parquet_processing(samples: Dict[str, List[str]], processor_instance, **_):
    output = processor.dict_accumulator({})

    for dataset_name, file_list in samples.items():
        for infile in file_list:
            print(f"Reading {infile}...")

            events = ak.from_parquet(infile)
            events.metadata = {
                "dataset": dataset_name,
                "filename": infile,
                "entrystart": 0,
                "entrystop": len(events),
                "data_format": DataFormatName.PARQUET.value,
            }

            result = processor_instance.process(events)

            if not output:
                output = result
                continue

            if "output_location" in result:
                if "output_location" in output:
                    output["output_location"].extend(result["output_location"])
                else:
                    output["output_location"] = result["output_location"]

            for key, value in result.items():
                if key == "output_location":
                    continue
                if key in output:
                    output[key] += value
                else:
                    output[key] = value

    return output


def DataFormatLoader(name: DataFormatName) -> DataFormatHandler:
    match name:
        case DataFormatName.ROOT:
            return DataFormatHandler(
                name=DataFormatName.ROOT,
                extension=".root",
                run=_run_root_processing,
            )
        case DataFormatName.PARQUET:
            return DataFormatHandler(
                name=DataFormatName.PARQUET,
                extension=".parquet",
                run=_run_parquet_processing,
            )
        case _:
            raise NotImplementedError(
                f"Data format '{name}' is not implemented. Supported formats: root, parquet."
            )


def resolve_data_format(requested_format: str, samples: Dict[str, List[str]]) -> DataFormatHandler:
    format_enum = DataFormatName.from_value(requested_format)
    handler = DataFormatLoader(format_enum)
    _validate_format_matches_samples(samples, handler.extension)
    return handler