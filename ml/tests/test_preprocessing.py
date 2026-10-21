from pathlib import Path

import numpy as np
import pytest

from preprocessing.build_dataset import _assign_splits, _load_edges, _sample_negatives
from preprocessing.config import DataConfig
from preprocessing.featurize import _fingerprint
from preprocessing.resolve_structures import _sample_ids

ASPIRIN_INCHI = "InChI=1S/C9H8O4/c1-6(10)13-8-5-3-2-4-7(8)9(11)12/h2-5H,1H3,(H,11,12)"


def test_config_loads_and_resolves_paths():
    cfg = DataConfig.load()
    assert cfg.raw["ddi_source"]["id_scheme"] == "drugbank"
    assert cfg.raw_dir.name == "raw"
    assert cfg.processed_dir.name == "processed"


def test_sample_ids_is_reproducible_and_bounded():
    ids = [f"DB{i:05d}" for i in range(1000)]
    a = _sample_ids(ids, max_drugs=50, seed=42)
    b = _sample_ids(ids, max_drugs=50, seed=42)
    c = _sample_ids(ids, max_drugs=50, seed=7)
    assert a == b
    assert len(a) == 50
    assert a != c


def test_sample_ids_returns_all_when_max_exceeds_population():
    ids = ["DB1", "DB2", "DB3"]
    assert _sample_ids(ids, max_drugs=10, seed=1) == sorted(ids)


def test_load_edges_dedupes_and_filters_unknown_drugs(tmp_path: Path):
    tsv = tmp_path / "edges.tsv"
    tsv.write_text("DB1\tDB2\nDB2\tDB1\nDB1\tDB1\nDB3\tDB4\n", encoding="utf-8")
    edges = _load_edges(tsv, valid_ids={"DB1", "DB2"})
    assert edges == [("DB1", "DB2")]


def test_sample_negatives_never_collide_with_positives():
    positives = {("DB1", "DB2"), ("DB2", "DB3")}
    drug_ids = ["DB1", "DB2", "DB3", "DB4", "DB5"]
    negatives = _sample_negatives(positives, drug_ids, n_needed=5, seed=0)
    assert all(pair not in positives for pair in negatives)
    assert len(negatives) == len(set(negatives))


def test_assign_splits_respects_fractions_and_covers_all_indices():
    n = 1000
    splits = _assign_splits(n, train_frac=0.7, val_frac=0.15, seed=3)
    assert len(splits) == n
    assert set(splits) == {"train", "val", "test"}
    counts = {s: splits.count(s) for s in ("train", "val", "test")}
    assert counts["train"] == 700
    assert counts["val"] == 150
    assert counts["test"] == 150


def test_fingerprint_shape_and_determinism():
    fp1 = _fingerprint(ASPIRIN_INCHI)
    fp2 = _fingerprint(ASPIRIN_INCHI)
    assert fp1 is not None
    assert fp1.shape == (256,)
    assert fp1.dtype == np.float32
    assert np.array_equal(fp1, fp2)
    assert fp1.sum() > 0


def test_fingerprint_returns_none_for_invalid_inchi():
    assert _fingerprint("not a real inchi") is None
