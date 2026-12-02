# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The MITRE Corporation
"""Check the capped, deterministic validation subsample used during training."""

import sys

import pytest

datasets = pytest.importorskip("datasets")

from ifce.modeling import train as training  # noqa: E402


def make(n):
    return datasets.Dataset.from_dict({"source": [f"s{i}" for i in range(n)]})


def test_larger_validation_split_is_subsampled_deterministically():
    first = training.subsample_validation(make(5000), 2000, seed=42)
    again = training.subsample_validation(make(5000), 2000, seed=42)
    other = training.subsample_validation(make(5000), 2000, seed=7)
    assert len(first) == 2000
    assert first["source"] == again["source"]
    assert first["source"] != other["source"]
    assert len(set(first["source"])) == 2000


@pytest.mark.parametrize("limit", [2000, 0, None])
def test_small_split_or_disabled_cap_is_left_unchanged(limit):
    dataset = make(1500)
    assert training.subsample_validation(dataset, limit, seed=42) is dataset


def test_cli_flag_defaults_to_2000(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train", "--data_dir_path", "x"])
    assert training.arg_parse().max_eval_samples == 2000
    monkeypatch.setattr(
        sys, "argv", ["train", "--data_dir_path", "x", "--max_eval_samples", "0"]
    )
    assert training.arg_parse().max_eval_samples == 0


def test_negative_max_eval_samples_is_rejected(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["train", "--data_dir_path", "x", "--max_eval_samples", "-1"]
    )
    with pytest.raises(SystemExit):
        training.arg_parse()
    with pytest.raises(ValueError, match="max_eval_samples"):
        training.subsample_validation(make(10), -1, seed=42)
