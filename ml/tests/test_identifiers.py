from preprocessing.identifiers import (
    normalize_chembl_id,
    normalize_drug_id,
    normalize_drugbank_id,
    normalize_inchikey,
    normalize_pair,
    normalize_pubchem_cid,
    resolve_canonical_drug_id,
)


def test_drugbank_normalization_back_compat():
    assert normalize_drugbank_id("DB1") == "DB00001"
    assert normalize_drugbank_id("db945") == "DB00945"
    assert normalize_drug_id("db945", "drugbank") == "DB00945"
    assert normalize_drugbank_id("DBXYZ") is None


def test_other_id_normalization():
    assert normalize_chembl_id("25") == "CHEMBL25"
    assert normalize_chembl_id("chembl190") == "CHEMBL190"
    assert normalize_pubchem_cid("2244") == "2244"
    assert normalize_inchikey("BSYNRYMUTXBXSQ-UHFFFAOYSA-N") == "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"


def test_resolve_canonical_priority():
    assert (
        resolve_canonical_drug_id(
            inchikey="BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
            pubchem_cid="2244",
            chembl_id="CHEMBL25",
            drugbank_id="DB00945",
        )
        == "INCHIKEY:BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    )
    assert resolve_canonical_drug_id(pubchem_cid="2244") == "PUBCHEM:2244"
    assert resolve_canonical_drug_id(chembl_id="25") == "CHEMBL:CHEMBL25"
    assert resolve_canonical_drug_id(drugbank_id="DB945") == "DRUGBANK:DB00945"


def test_pair_normalization():
    assert normalize_pair("DB1", "DB2", "drugbank") == ("DB00001", "DB00002")
    assert normalize_pair("DB1", "DB1", "drugbank") is None

