"""Every model type in the arch table either has a cluster adapter or is
listed in UNSUPPORTED with the reason it is not split, so a new
architecture cannot reach a cluster without a decision."""
from __future__ import annotations

from gmlx.cluster import contract, families
from gmlx.load.arch_table import ARCH_TABLE


def test_every_arch_table_model_type_is_registered_or_unsupported():
    types = {e.model_type for e in ARCH_TABLE.values()}
    registered = set(contract.registered())
    missing = sorted(types - registered - set(families.UNSUPPORTED))
    assert not missing, f"no cluster decision for {missing}: register an adapter or " \
                        "add it to UNSUPPORTED in gmlx/cluster/families.py with a reason"
    assert not registered & set(families.UNSUPPORTED)


def test_the_lists_name_only_arch_table_types_and_give_reasons():
    types = {e.model_type for e in ARCH_TABLE.values()}
    assert set(contract.registered()) <= types
    assert set(families.UNSUPPORTED) <= types
    assert all(r.strip() for r in families.UNSUPPORTED.values())
    assert contract.adapter_for("gemma3n") is None
    assert "not yet read" in contract.unsupported_reason("gemma3n")
    assert contract.unsupported_reason("not_a_model") == "no cluster adapter for this model type"
