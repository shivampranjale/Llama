from src.agents.validator import validate_report


def test_validator_flags_unmatched_and_uncited_ai_interpretation() -> None:
    report = (
        "## Scope and observed facts\n"
        "Fact [S9]\n"
        "## AI interpretation\n"
        "The company will outperform.\n"
        "## Key risks\n"
        "Risks exist.\n"
    )

    _, warnings = validate_report(
        report,
        [{"id": "S1", "url": "https://example.test"}],
        [],
    )

    assert any("citation IDs without" in warning for warning in warnings)
    assert any("unsupported claims" in warning for warning in warnings)


def test_validator_does_not_flag_an_interpretation_that_was_not_generated() -> None:
    report = (
        "## Scope and observed facts\n"
        "Fact.\n"
        "## AI interpretation\n"
        "AI interpretation was not generated because no API key is configured.\n"
        "## Key risks\n"
        "Risks exist.\n"
    )

    _, warnings = validate_report(
        report, [{"id": "S1", "url": "https://example.test"}], []
    )

    assert not any("unsupported claims" in warning for warning in warnings)
