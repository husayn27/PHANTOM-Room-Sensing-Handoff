"""Logical dataset cohorts; names do not attest the physical firmware automatically."""
from pathlib import Path


def dataset_cohort(dataset):
    name = Path(dataset).resolve().name
    return {'presence': 'original-auto-scale-v1',
            'presence-fixed-scale': 'rx-fixed-scale-v1'}.get(name, 'dataset:' + name)
