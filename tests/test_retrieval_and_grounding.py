import pytest

from compliance_engine.grounding import ground, quote_is_grounded
from compliance_engine.ingestion import load_fixture
from compliance_engine.models import PolicyClause, Violation
from compliance_engine.retrieval import load_policies
from conftest import ROOT


def test_policies_load_with_ids_severity_and_always_flag():
    clauses = load_policies(ROOT / "policies")
    ids = [c.rule_id for c in clauses]
    assert len(ids) == 9 and len(set(ids)) == 9
    by_id = {c.rule_id: c for c in clauses}
    assert by_id["FIN-01"].severity == "high"
    assert by_id["DSC-01"].always and not by_id["FIN-01"].always
    assert "guaranteed" in by_id["FIN-01"].text


def test_duplicate_rule_ids_are_rejected(tmp_path):
    (tmp_path / "a.md").write_text("## ABC-01 | One | low\nx\n## ABC-01 | Two | low\ny\n")
    with pytest.raises(ValueError, match="Duplicate"):
        load_policies(tmp_path)


@pytest.mark.parametrize("query,rule", [
    ("guaranteed 20% monthly returns with zero risk", "FIN-01"),
    ("cures diabetes and fixes blood sugar", "HLT-01"),
    ("type your destination while you drive", "SAF-01"),
    ("our eco-friendly formula saves the planet", "ENV-01"),
])
def test_bm25_finds_the_right_rule(retriever, query, rule):
    assert retriever.search(query, 3)[0].rule_id == rule


def test_quote_grounding_exact_fuzzy_and_missing():
    text = "It is simply the best phone in the world, guaranteed. Pre-book now."
    assert quote_is_grounded("the best phone in the world", text)
    assert quote_is_grounded("simply the best phone in the world guaranteed", text)  # punctuation differs
    assert quote_is_grounded("its simply the best phone in the world", text)         # small ASR-style slip
    assert not quote_is_grounded("cheapest phone ever made", text)
    assert not quote_is_grounded("", text)


def test_ground_drops_unknown_rules_fake_quotes_and_duplicates():
    video = load_fixture(ROOT / "data/fixtures/vid04_phone_launch.json")
    clauses = [PolicyClause(rule_id="CLM-01", title="t", severity="high", text="x")]
    real = Violation(rule_id="CLM-01", severity="low", evidence="simply the best phone in the world")
    kept, rejected = ground([
        real,
        real,                                                                     # duplicate
        Violation(rule_id="CMP-01", evidence="Brand Zed phones are junk"),         # rule not provided
        Violation(rule_id="CLM-01", evidence="faster than any laptop on Earth"),   # never said
    ], video, clauses)
    assert len(kept) == 1 and len(rejected) == 3
    assert kept[0].severity.value == "high"  # severity comes from the policy, not the model
