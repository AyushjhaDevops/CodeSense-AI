"""Tests for the shared-backbone CodeSenseNet dual encoder."""

import pytest
import torch

from app.models.config import ModelConfig
from app.models.dual_encoder import (
    CodeEncoder,
    CodeSenseNet,
    ProjectionHead,
    QueryEncoder,
)


@pytest.fixture
def small_config():
    return ModelConfig(
        vocab_size=512,
        d_model=32,
        num_heads=4,
        num_layers=2,
        feed_forward_dim=64,
        max_sequence_length=16,
        projection_dim=16,
        dropout=0.0,
    )


@pytest.fixture
def model(small_config):
    instance = CodeSenseNet(small_config)
    instance.eval()
    return instance


def test_projection_head_output_shape():
    head = ProjectionHead(d_model=32, projection_dim=16)

    output = head(torch.randn(4, 32))

    assert output.shape == (4, 16)


def test_projection_head_outputs_unit_vectors():
    head = ProjectionHead(d_model=32, projection_dim=16)

    output = head(torch.randn(4, 32))

    torch.testing.assert_close(
        torch.linalg.vector_norm(output, dim=-1),
        torch.ones(4),
    )


def test_projection_head_supports_gradients():
    head = ProjectionHead(d_model=32, projection_dim=16)
    inputs = torch.randn(3, 32, requires_grad=True)

    head(inputs).sum().backward()

    assert inputs.grad is not None

    for parameter in head.parameters():
        assert parameter.grad is not None


def test_projection_head_rejects_wrong_input_rank():
    head = ProjectionHead(d_model=32, projection_dim=16)

    with pytest.raises(ValueError, match="shape"):
        head(torch.randn(2, 3, 32))


def test_query_encoder_initialization(small_config):
    encoder = QueryEncoder(small_config)

    assert encoder.projection is not None


def test_code_encoder_initialization(small_config):
    encoder = CodeEncoder(small_config)

    assert encoder.projection is not None


def test_encoder_heads_reject_invalid_config():
    with pytest.raises(TypeError, match="ModelConfig"):
        QueryEncoder({"d_model": 32})

    with pytest.raises(TypeError, match="ModelConfig"):
        CodeEncoder({"d_model": 32})


def test_model_has_one_shared_backbone(model):
    embedding_calls = []
    encoder_calls = []

    def record_embedding(module, inputs, output):
        embedding_calls.append(module)

    def record_encoder(module, inputs, output):
        encoder_calls.append(module)

    embedding_hook = model.embedding.register_forward_hook(record_embedding)
    encoder_hook = model.encoder.register_forward_hook(record_encoder)

    try:
        model.encode_queries(torch.tensor([[4, 5, 0]]))
        model.encode_code(torch.tensor([[6, 7, 0]]))
    finally:
        embedding_hook.remove()
        encoder_hook.remove()

    assert len(embedding_calls) == 2
    assert len(encoder_calls) == 2
    assert all(module is model.embedding for module in embedding_calls)
    assert all(module is model.encoder for module in encoder_calls)

    assert model.query_encoder.projection is not model.code_encoder.projection

    parameter_ids = [id(parameter) for parameter in model.parameters()]
    assert len(parameter_ids) == len(set(parameter_ids))


def test_query_encoding_output_shape(model):
    input_ids = torch.tensor(
        [
            [4, 5, 6, 0, 0],
            [7, 8, 9, 10, 0],
        ]
    )

    output = model.encode_queries(input_ids)

    assert output.shape == (2, model.config.projection_dim)


def test_code_encoding_output_shape(model):
    input_ids = torch.tensor(
        [
            [11, 12, 13, 14, 0],
            [15, 16, 0, 0, 0],
        ]
    )

    output = model.encode_code(input_ids)

    assert output.shape == (2, model.config.projection_dim)


def test_query_and_code_embeddings_are_normalized(model):
    query_ids = torch.tensor([[4, 5, 6, 0], [7, 8, 0, 0]])
    code_ids = torch.tensor([[9, 10, 11, 0], [12, 13, 14, 15]])

    result = model(
        query_ids,
        code_ids,
    )

    for key in ("query_embeddings", "code_embeddings"):
        norms = torch.linalg.vector_norm(result[key], dim=-1)

        torch.testing.assert_close(norms, torch.ones_like(norms))


def test_forward_returns_query_and_code_embeddings(model):
    query_ids = torch.tensor([[4, 5, 6, 0]])
    code_ids = torch.tensor([[7, 8, 9, 10]])

    result = model(query_ids, code_ids)

    assert set(result) == {"query_embeddings", "code_embeddings"}
    assert result["query_embeddings"].shape == (1, 16)
    assert result["code_embeddings"].shape == (1, 16)


def test_forward_supports_different_query_and_code_batch_sizes(model):
    query_ids = torch.tensor([[4, 5, 0], [6, 7, 8]])
    code_ids = torch.tensor([[9, 10, 11, 12]])

    result = model(query_ids, code_ids)

    assert result["query_embeddings"].shape == (2, 16)
    assert result["code_embeddings"].shape == (1, 16)


def test_integer_attention_mask_uses_tokenizer_convention(model):
    input_ids = torch.tensor([[4, 5, 6, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 0, 0]])

    output_with_mask = model.encode_queries(input_ids, attention_mask)
    output_without_mask = model.encode_queries(input_ids)

    torch.testing.assert_close(output_with_mask, output_without_mask)


def test_boolean_attention_mask_is_supported(model):
    input_ids = torch.tensor([[4, 5, 0]])
    attention_mask = torch.tensor([[True, True, False]])

    output = model.encode_queries(input_ids, attention_mask)

    assert output.shape == (1, 16)


def test_padding_does_not_change_valid_representation(model):
    short_ids = torch.tensor([[4, 5, 6]])
    padded_ids = torch.tensor([[4, 5, 6, 0, 0, 0]])

    short_output = model.encode_queries(short_ids)
    padded_output = model.encode_queries(padded_ids)

    torch.testing.assert_close(
        short_output,
        padded_output,
        atol=1e-6,
        rtol=1e-5,
    )


def test_model_supports_backpropagation(small_config):
    model = CodeSenseNet(small_config)

    query_ids = torch.tensor([[4, 5, 6, 0]])
    code_ids = torch.tensor([[7, 8, 9, 0]])

    result = model(query_ids, code_ids)

    loss = result["query_embeddings"].sum() + result["code_embeddings"].sum()

    loss.backward()

    assert model.embedding.token_embedding.embedding.weight.grad is not None
    assert (
        model.encoder.layers[0].self_attention.query_projection.weight.grad is not None
    )
    assert model.query_encoder.projection.network[0].weight.grad is not None
    assert model.code_encoder.projection.network[0].weight.grad is not None


def test_model_rejects_invalid_input_rank(model):
    with pytest.raises(ValueError, match="shape"):
        model.encode_queries(torch.tensor([4, 5, 6]))


def test_model_rejects_non_integer_token_ids(model):
    with pytest.raises(TypeError, match="torch.long"):
        model.encode_queries(torch.tensor([[4.0, 5.0]]))


def test_model_rejects_token_ids_outside_vocabulary(model):
    with pytest.raises(ValueError, match="outside the vocabulary"):
        model.encode_queries(torch.tensor([[4, 512]]))


def test_model_rejects_sequence_longer_than_config(model):
    input_ids = torch.ones((1, 17), dtype=torch.long)

    with pytest.raises(ValueError, match="maximum"):
        model.encode_queries(input_ids)


def test_model_rejects_incorrect_attention_mask_shape(model):
    input_ids = torch.tensor([[4, 5, 0]])
    attention_mask = torch.tensor([[1, 1]])

    with pytest.raises(ValueError, match="match input_ids shape"):
        model.encode_queries(input_ids, attention_mask)


def test_model_rejects_attention_mask_with_non_binary_values(model):
    input_ids = torch.tensor([[4, 5, 0]])
    attention_mask = torch.tensor([[1, 2, 0]])

    with pytest.raises(ValueError, match="0 or 1"):
        model.encode_queries(input_ids, attention_mask)


def test_model_rejects_attention_mask_inconsistent_with_padding(model):
    input_ids = torch.tensor([[4, 5, 0]])
    attention_mask = torch.tensor([[1, 1, 1]])

    with pytest.raises(ValueError, match="non-padding"):
        model.encode_queries(input_ids, attention_mask)


def test_model_rejects_all_padding_sequences(model):
    input_ids = torch.zeros((2, 5), dtype=torch.long)

    with pytest.raises(ValueError, match="at least one"):
        model.encode_queries(input_ids)


def test_model_rejects_empty_batch(model):
    input_ids = torch.empty((0, 5), dtype=torch.long)

    with pytest.raises(ValueError, match="non-empty"):
        model.encode_queries(input_ids)


def test_model_rejects_empty_sequence(model):
    input_ids = torch.empty((2, 0), dtype=torch.long)

    with pytest.raises(ValueError, match="non-empty"):
        model.encode_queries(input_ids)


def test_model_rejects_invalid_attention_mask_type(model):
    input_ids = torch.tensor([[4, 5, 0]])

    with pytest.raises(TypeError, match="torch.Tensor"):
        model.encode_queries(input_ids, [1, 1, 0])


def test_model_rejects_floating_point_attention_mask(model):
    input_ids = torch.tensor([[4, 5, 0]])
    attention_mask = torch.tensor([[1.0, 1.0, 0.0]])

    with pytest.raises(TypeError, match="boolean or integer"):
        model.encode_queries(input_ids, attention_mask)


def test_model_rejects_invalid_config():
    with pytest.raises(TypeError, match="ModelConfig"):
        CodeSenseNet({"vocab_size": 512})
