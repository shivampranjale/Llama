# Architecture

The application separates provider access, deterministic calculations, orchestration,
and presentation:

1. Streamlit provides a Dashboard selector for US or NSE market overviews and accepts
   company names or ticker symbols for the LangGraph workflow.
2. The query router sends general questions to the configured LLM or stock requests to
   the ticker resolver.
3. The resolver uses Yahoo Finance search results and surfaces ambiguous exchange
   listings instead of silently picking one.
4. LangGraph plans bounded market-data and news tool calls. A `ToolNode` executes
   those calls, and downstream nodes parse the evidence.
5. Technical indicators and comparison series are calculated deterministically with
   pandas and NumPy.
6. The report combines observed facts and citations with a clearly labeled LLM
   interpretation. The validator checks evidence and missing-data disclosures.
7. The UI exposes report sources, timestamps, missing-data warnings, tool traces,
   available token usage/cost estimates, charts, and a PDF download.

The US overview uses Yahoo Finance's predefined US most-active screen. The NSE overview
uses a custom Yahoo Finance screen filtered to India (`region=in`) and NSE (`exchange=NSI`).
External data is supplied by Yahoo Finance through yfinance and Tavily Web Search.
Provider content is best-effort and may be delayed, incomplete, or unavailable.
