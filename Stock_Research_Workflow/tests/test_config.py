from src.config import Settings, create_chat_model, load_settings


def test_chat_model_matches_reference_notebook_configuration() -> None:
    settings = Settings(
        openai_api_key="test-key",
        openai_base_url=None,
        openai_model="gpt-5.6-luna",
        tavily_api_key=None,
        input_usd_per_1m=None,
        output_usd_per_1m=None,
    )

    model = create_chat_model(settings)

    assert model is not None
    assert model.model_name == "gpt-5.6-luna"
    assert model.reasoning_effort == "none"
    assert model.temperature is None


def test_workspace_env_sets_gpt56_luna_pricing() -> None:
    settings = load_settings()

    assert settings.openai_model == "gpt-5.6-luna"
    assert settings.input_usd_per_1m == 0.20
    assert settings.output_usd_per_1m == 1.20
