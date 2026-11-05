import pytest

from preprocessing.schemas import DrugRecord, DrugSideEffectRecord, InteractionRecord, ProvenanceRecord


def test_interaction_record_validates_binary_label_and_distinct_drugs():
    ok = InteractionRecord(drug_a="DB00001", drug_b="DB00002", label=1, source="unit-test")
    assert ok.label == 1
    with pytest.raises(ValueError):
        InteractionRecord(drug_a="DB00001", drug_b="DB00001", label=1, source="unit-test")
    with pytest.raises(ValueError):
        InteractionRecord(drug_a="DB00001", drug_b="DB00002", label=2, source="unit-test")


def test_drug_record_requires_non_blank_canonical_id():
    with pytest.raises(ValueError):
        DrugRecord(canonical_id=" ", source="unit-test")


def test_side_effect_record_validates_frequency_range():
    ok = DrugSideEffectRecord(
        drug_id="DB00001",
        side_effect_id="SE:001",
        relation="causes",
        frequency=0.7,
        source="unit-test",
    )
    assert ok.frequency == 0.7
    with pytest.raises(ValueError):
        DrugSideEffectRecord(
            drug_id="DB00001",
            side_effect_id="SE:001",
            relation="causes",
            frequency=1.2,
            source="unit-test",
        )


def test_provenance_requires_non_negative_count():
    with pytest.raises(ValueError):
        ProvenanceRecord(
            source_name="x",
            license="y",
            retrieved_at_utc="2026-01-01T00:00:00Z",
            identifier_scheme="drugbank",
            record_count=-1,
        )

