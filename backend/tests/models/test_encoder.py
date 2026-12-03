"""Tests for custom encoder blocks and stacks."""

import pytest
import torch

from app.models.config import ModelConfig
from app.models.encoder import EncoderBlock, EncoderStack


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


def test_encoder_block_output_shape():
    block = EncoderBlock(32, 4, 64, dropout=0.0)

    inputs = torch.randn(2, 7, 32)

    assert block(inputs).shape == (2, 7, 32)


def test_encoder_block_supports_padding_mask():
    block = EncoderBlock(32, 4, 64, dropout=0.0)

    inputs = torch.randn(2, 6, 32)
    mask = torch.tensor(
        [
            [False, False, False, True, True, True],
            [False, False, False, False, True, True],
        ]
    )

    output = block(inputs, mask)

    assert torch.count_nonzero(output.masked_select(mask.unsqueeze(-1))) == 0
    assert torch.isfinite(output).all()


def test_encoder_block_padding_positions_do_not_affect_valid_outputs():
    torch.manual_seed(42)

    block = EncoderBlock(32, 4, 64, dropout=0.0)
    block.eval()

    inputs = torch.randn(1, 5, 32)
    mask = torch.tensor([[False, False, False, True, True]])

    changed_inputs = inputs.clone()
    changed_inputs[:, 3:, :] = torch.randn(1, 2, 32) * 1000

    original_output = block(inputs, mask)
    changed_output = block(changed_inputs, mask)

    torch.testing.assert_close(
        original_output[:, :3],
        changed_output[:, :3],
    )


def test_encoder_block_rejects_fully_padded_sequence():
    block = EncoderBlock(32, 4, 64)

    inputs = torch.randn(2, 5, 32)
    mask = torch.ones(2, 5, dtype=torch.bool)

    with pytest.raises(ValueError, match="at least one"):
        block(inputs, mask)


def test_encoder_block_rejects_invalid_mask_shape():
    block = EncoderBlock(32, 4, 64)

    inputs = torch.randn(2, 5, 32)
    mask = torch.zeros(2, 4, dtype=torch.bool)

    with pytest.raises(ValueError, match="padding_mask"):
        block(inputs, mask)


def test_encoder_block_rejects_non_boolean_mask():
    block = EncoderBlock(32, 4, 64)

    inputs = torch.randn(2, 5, 32)
    mask = torch.zeros(2, 5)

    with pytest.raises(TypeError, match="boolean"):
        block(inputs, mask)


def test_encoder_block_supports_backpropagation():
    block = EncoderBlock(32, 4, 64)

    inputs = torch.randn(2, 5, 32, requires_grad=True)

    block(inputs).sum().backward()

    assert inputs.grad is not None

    for parameter in block.parameters():
        assert parameter.grad is not None


def test_encoder_stack_uses_configured_number_of_layers(small_config):
    stack = EncoderStack(small_config)

    assert len(stack.layers) == small_config.num_layers


def test_encoder_stack_output_shape(small_config):
    stack = EncoderStack(small_config)

    inputs = torch.randn(2, 8, 32)

    assert stack(inputs).shape == (2, 8, 32)


def test_encoder_stack_applies_padding_mask_to_every_layer(small_config):
    stack = EncoderStack(small_config)

    inputs = torch.randn(2, 8, 32)
    mask = torch.tensor(
        [
            [False, False, False, False, True, True, True, True],
            [False, False, False, True, True, True, True, True],
        ]
    )

    output = stack(inputs, mask)

    assert torch.count_nonzero(output.masked_select(mask.unsqueeze(-1))) == 0
    assert torch.isfinite(output).all()


def test_encoder_stack_rejects_fully_padded_sequence(small_config):
    stack = EncoderStack(small_config)

    inputs = torch.randn(2, 8, 32)
    mask = torch.ones(2, 8, dtype=torch.bool)

    with pytest.raises(ValueError, match="at least one"):
        stack(inputs, mask)


def test_encoder_stack_rejects_wrong_feature_dimension(small_config):
    stack = EncoderStack(small_config)

    with pytest.raises(ValueError, match="feature dimension"):
        stack(torch.randn(2, 8, 16))


def test_encoder_stack_rejects_invalid_config():
    with pytest.raises(TypeError, match="ModelConfig"):
        EncoderStack({"d_model": 32})


def test_encoder_stack_supports_backpropagation(small_config):
    stack = EncoderStack(small_config)

    inputs = torch.randn(2, 8, 32, requires_grad=True)

    stack(inputs).sum().backward()

    assert inputs.grad is not None

    for parameter in stack.parameters():
        assert parameter.grad is not None


def test_encoder_stack_eval_mode_is_deterministic(small_config):
    stack = EncoderStack(small_config)
    stack.eval()

    inputs = torch.randn(2, 8, 32)

    torch.testing.assert_close(stack(inputs), stack(inputs))
