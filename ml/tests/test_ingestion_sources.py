from pathlib import Path

import pytest

from preprocessing.ingestion import ingest_interaction_records, private_data_path
from preprocessing.sources.chch_miner import load_chch_miner_interactions
from preprocessing.sources.drugbank import load_drugbank_drugs
from preprocessing.sources.pubchem import load_pubchem_drugs


def test_private_data_path_rejects_traversal(tmp_path: Path):
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(ValueError):
        private_data_path("..\\outside\\data.csv", root)


def test_ingest_interaction_records_normalizes_pairs(tmp_path: Path):
    data_root = tmp_path / "private"
    data_root.mkdir()
    src = data_root / "ddi.csv"
    src.write_text("drug_a,drug_b,label\nDB2,DB1,1\nDB1,DB1,1\n", encoding="utf-8")
    records, provenance = ingest_interaction_records(
        path=src,
        data_root=data_root,
        source_name="unit",
        license_text="unit",
        label_column="label",
    )
    assert len(records) == 1
    assert records[0].drug_a == "DB00001"
    assert records[0].drug_b == "DB00002"
    assert provenance.record_count == 1


def test_chch_miner_loader(tmp_path: Path):
    src = tmp_path / "chch.tsv"
    src.write_text("DB1\tDB2\nDB2\tDB1\nDB3\tDB3\n", encoding="utf-8")
    records, provenance = load_chch_miner_interactions(src)
    assert len(records) == 1
    assert provenance.record_count == 1


def test_pubchem_loader(tmp_path: Path):
    src = tmp_path / "pubchem.csv"
    src.write_text(
        "cid,name,smiles,inchikey,inchi\n"
        "2244,Aspirin,CC(=O)OC1=CC=CC=C1C(=O)O,BSYNRYMUTXBXSQ-UHFFFAOYSA-N,InChI=1S/...\n",
        encoding="utf-8",
    )
    drugs, provenance = load_pubchem_drugs(src)
    assert len(drugs) == 1
    assert drugs[0].canonical_id.startswith("INCHIKEY:")
    assert provenance.identifier_scheme == "pubchem_cid"


def test_drugbank_loader_uses_authorized_root(tmp_path: Path):
    private_root = tmp_path / "private-data"
    private_root.mkdir()
    src = private_root / "drugbank.csv"
    src.write_text(
        "drugbank_id,name,smiles,inchi,inchikey\n"
        "DB00945,Aspirin,CC(=O)OC1=CC=CC=C1C(=O)O,InChI=1S/...,BSYNRYMUTXBXSQ-UHFFFAOYSA-N\n",
        encoding="utf-8",
    )
    drugs, provenance = load_drugbank_drugs(
        path=src,
        data_root=private_root,
    )
    assert len(drugs) == 1
    assert drugs[0].drugbank_id == "DB00945"
    assert provenance.identifier_scheme == "drugbank"
