"""The core data and measurement modules work without optional Torch."""

import sys
import subprocess


def test_core_data_and_measurement_work_without_torch() -> None:
    script = """
import sys

sys.modules["torch"] = None

from domainlib.domain import SequenceDomain
from domainlib.datasets import RecordDataset
from domainlib.environment import Environment
from domainlib.measurement import collect

environment = Environment()
domain = SequenceDomain([10, 20, 30])
environment.sources["values"] = domain
dataset = RecordDataset(collect(environment.sources["values"], [2, 0, 1]))
first, second = dataset.split([2 / 3, 1 / 3], shuffle_strata=False)
assert list(first) == [30, 10]
assert list(second) == [20]
"""
    subprocess.run([sys.executable, "-c", script], check=True)
