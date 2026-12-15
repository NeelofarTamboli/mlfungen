"""Unit tests for the context-aware CNN architecture."""

import unittest

import torch

from models.cnn_v2 import (
    ModelConfig,
    build_model,
    codes_to_one_hot,
    dilation_schedule,
    receptive_field,
    usage_loss,
)


class CNNTests(unittest.TestCase):
    def test_two_kb_receptive_field_covers_input(self) -> None:
        dilations = dilation_schedule(2000, stem_kernel_size=11)
        self.assertEqual(dilations, (1, 2, 4, 8, 16, 32, 64, 128, 256, 512))
        self.assertGreaterEqual(receptive_field(11, dilations), 2000)

    def test_dilated_model_returns_one_logit_per_sequence(self) -> None:
        model = build_model(ModelConfig(context=80, channels=4, dropout=0.0))
        output = model(torch.zeros(3, 4, 80))
        self.assertEqual(tuple(output.shape), (3,))
        self.assertGreaterEqual(model.receptive_field, 80)

    def test_ambiguous_base_is_all_zero(self) -> None:
        codes = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.uint8)
        one_hot = codes_to_one_hot(codes)
        self.assertEqual(tuple(one_hot.shape), (1, 4, 5))
        self.assertTrue(torch.equal(one_hot[0, :, 4], torch.zeros(4)))
        self.assertTrue(torch.equal(one_hot.sum(dim=1), torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0]])))

    def test_masked_model_matches_same_model_with_zeroed_flanks(self) -> None:
        full = build_model(ModelConfig(context=10000, channels=4)).eval()
        masked = build_model(ModelConfig(context=10000, channels=4, visible_context=2000)).eval()
        masked.load_state_dict(full.state_dict())
        self.assertEqual(masked.dilations, full.dilations)
        sequence = torch.rand(2, 4, 10000)
        zeroed = torch.zeros_like(sequence)
        zeroed[..., 4000:6000] = sequence[..., 4000:6000]
        with torch.no_grad():
            torch.testing.assert_close(masked(sequence), full(zeroed), rtol=0, atol=0)

    def test_usage_loss_accepts_soft_targets(self) -> None:
        loss = usage_loss(torch.tensor([0.0, 1.0]), torch.tensor([0.25, 0.75]))
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
