# Design decisions

- User identifiers are limited to three securities per request.
- Ambiguous company-name results are returned for selection; the resolver does not
  guess between exchanges.
- Fundamentals and news are optional provider data. Missing values remain `N/A`
  and carry warnings rather than being imputed.
- Technical indicators are computed in Python from daily close prices, not generated
  by the language model.
- AI-generated interpretation is separate from deterministically formatted facts.
- API credentials are read from the process environment or the workspace-root
  `.env`; credentials are never shown in the interface or logs.
- Provider failures appear in warnings and tool traces. LLM responses are not
  fabricated if no API key is configured.
