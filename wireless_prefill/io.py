"""Portable JSON and optional event-log writers."""
import csv
import gzip
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .simulator import EVENT_FIELDS


def clean(value):
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n', encoding='utf-8')


def csv_gz(path, fields, rows):
    with gzip.open(path, 'wt', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_logs(directory, result, marks):
    directory = Path(directory)
    requests = [asdict(r) for r in result.requests]
    csv_gz(directory/'requests.csv.gz', list(requests[0]), requests)
    batches = [{**asdict(b), 'request_ids': ' '.join(map(str, b.request_ids))} for b in result.batches]
    csv_gz(directory/'batches.csv.gz', ['batch_id','gpu_id','request_ids','start','end','energy_j'], batches)
    csv_gz(directory/'events.csv.gz', EVENT_FIELDS, (dict(zip(EVENT_FIELDS, e)) for e in result.events))
    csv_gz(directory/'channel_marks.csv.gz', list(marks[0]), marks)
    write_json(directory/'boundaries.json', result.boundaries)
