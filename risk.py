"""Combine the three fixed trip-risk forecasts at their common issue time."""
import csv
import json
import math
from pathlib import Path


def _log_odds(value):
    probability = float(value)
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError('Trip probability must be finite and between zero and one')
    probability = min(1 - 1e-6, max(1e-6, probability))
    return math.log(probability / (1 - probability))


def _keyed(rows):
    lookup = {str(row['row_id']): row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError('Duplicate row ID in Task A predictions')
    return lookup


def combine_risk(test_dir, outputs):
    """Return one probability and fixed-cutoff flag per requested feeder block."""
    config = json.loads(Path(__file__).with_name('risk_config.json').read_text())
    with (Path(test_dir) / 'task_a_rows.csv').open(encoding='utf-8-sig', newline='') as stream:
        requests = list(csv.DictReader(stream))
    request_ids = _keyed(requests).keys()
    predictions = {model: _keyed(outputs[model]) for model in config['weights']}
    if any(rows.keys() != request_ids for rows in predictions.values()):
        raise ValueError('Prediction rows must match Task A requests')

    results = []
    for row in requests:
        row_id = row['row_id']
        logit = sum(weight * _log_odds(predictions[model][row_id]['trip_prob'])
                    for model, weight in config['weights'].items())
        probability = round(1 / (1 + math.exp(-logit)), 8)
        results.append({'row_id': row_id, 'trip_prob': probability,
                        'trip_flag': int(probability >= config['threshold'])})
    return results
