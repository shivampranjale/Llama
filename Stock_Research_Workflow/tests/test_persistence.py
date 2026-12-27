from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.config import Settings
from src.graph import create_research_graph
from src.persistence import SessionStore


def test_sqlite_sessions_and_conversation_memory_survive_reopening(
    tmp_path: Any,
) -> None:
    database_path = tmp_path / "sessions.sqlite"
    settings = Settings(None, None, "test-model", None, None, None)
    model_calls: list[list[Any]] = []

    class MemoryModel:
        def invoke(self, messages: list[Any]) -> AIMessage:
            model_calls.append(messages)
            return AIMessage(content=f"Answer {len(model_calls)}")

    store = SessionStore(database_path)
    user = store.get_or_create_user("Shivam")
    session = store.create_session(user.username_key)
    thread_config = {"configurable": {"thread_id": session.session_id}}
    graph = create_research_graph(
        settings, llm=MemoryModel(), checkpointer=store.checkpointer
    )
    graph.invoke(
        {
            "query": "What is a stock split?",
            "identifiers": [],
            "messages": [HumanMessage(content="What is a stock split?")],
        },
        config=thread_config,
    )
    store.update_session(
        user.username_key, session.session_id, "What is a stock split?"
    )
    store.close()

    reopened_store = SessionStore(database_path)
    saved_user = reopened_store.get_or_create_user("shivam")
    assert saved_user == user
    saved_session = reopened_store.list_sessions(saved_user.username_key)[0]
    assert saved_session.session_id == session.session_id
    assert saved_session.title == "What is a stock split?"

    reopened_graph = create_research_graph(
        settings, llm=MemoryModel(), checkpointer=reopened_store.checkpointer
    )
    reopened_graph.invoke(
        {
            "query": "Can you give an example?",
            "identifiers": [],
            "messages": [HumanMessage(content="Can you give an example?")],
        },
        config=thread_config,
    )

    conversation = [
        message.content
        for message in model_calls[-1]
        if isinstance(message, (HumanMessage, AIMessage))
    ]
    assert conversation == [
        "What is a stock split?",
        "Answer 1",
        "Can you give an example?",
    ]
    saved_messages = reopened_graph.get_state(thread_config).values["messages"]
    assert [message.content for message in saved_messages if isinstance(message, AIMessage)] == [
        "Answer 1",
        "Answer 2",
    ]
    reopened_store.close()


def test_username_keys_are_case_insensitive_and_sessions_are_isolated(
    tmp_path: Any,
) -> None:
    store = SessionStore(tmp_path / "users.sqlite")
    alice = store.get_or_create_user("Alice")
    alice_again = store.get_or_create_user("alice")
    bob = store.get_or_create_user("Bob")

    alice_session = store.create_session(alice.username_key)
    bob_session = store.create_session(bob.username_key)
    store.update_session(alice.username_key, alice_session.session_id, "Alice's first")

    assert alice_again == alice
    assert [item.session_id for item in store.list_sessions(alice.username_key)] == [
        alice_session.session_id
    ]
    assert [item.session_id for item in store.list_sessions(bob.username_key)] == [
        bob_session.session_id
    ]
    with pytest.raises(KeyError):
        store.update_session(bob.username_key, alice_session.session_id, "Not yours")
    store.close()


def test_username_validation_rejects_empty_and_unsupported_characters(
    tmp_path: Any,
) -> None:
    store = SessionStore(tmp_path / "invalid-user.sqlite")

    for username in ("", "user name", "bad/name", "a" * 65):
        with pytest.raises(ValueError):
            store.get_or_create_user(username)

    store.close()
