from src.utils.research_inputs import research_identifiers


def test_selected_listings_are_used_when_manual_entry_is_empty() -> None:
    assert research_identifiers("", ["BBIT"]) == ["BBIT"]


def test_manual_identifiers_override_selected_listings_and_deduplicate() -> None:
    assert research_identifiers(" AAPL, msft, AAPL ", ["BBIT"]) == ["AAPL", "msft"]
