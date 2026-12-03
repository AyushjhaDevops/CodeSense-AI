"""Tests for natural-language dataset query annotations."""

from dataclasses import FrozenInstanceError

import pytest

from app.schemas.dataset import DatasetQuery


def test_creates_valid_dataset_query():
    query = DatasetQuery(
        query_id="query-001",
        query_text="Find a function that adds two numbers",
        chunk_id="chunk-001",
    )

    assert query.query_id == "query-001"
    assert query.query_text.startswith("Find a function")
    assert query.chunk_id == "chunk-001"


@pytest.mark.parametrize("field_name", ["query_id", "query_text", "chunk_id"])
def test_rejects_empty_query_fields(field_name):
    values = {
        "query_id": "query-001",
        "query_text": "Find a function",
        "chunk_id": "chunk-001",
    }
    values[field_name] = " "

    with pytest.raises(ValueError, match=f"{field_name} must not be empty"):
        DatasetQuery(**values)


@pytest.mark.parametrize("field_name", ["query_id", "query_text", "chunk_id"])
def test_rejects_non_string_query_fields(field_name):
    values = {
        "query_id": "query-001",
        "query_text": "Find a function",
        "chunk_id": "chunk-001",
    }
    values[field_name] = None

    with pytest.raises(TypeError, match=f"{field_name} must be a string"):
        DatasetQuery(**values)


def test_dataset_query_is_immutable():
    query = DatasetQuery(
        query_id="query-001",
        query_text="Find a function",
        chunk_id="chunk-001",
    )

    with pytest.raises(FrozenInstanceError):
        query.query_text = "Changed query"
