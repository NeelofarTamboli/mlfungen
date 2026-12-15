"""Unit tests for the context-aware CNN architecture."""

import unittest

import torch

from models.cnn_v2 import (
    ModelConfig,
    build_model,
    codes_to_one_hot,
    config_from_checkpoint,
    dilation_schedule,
    positional_features,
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

    def test_local_global_model_routes_center_window_and_full_context(self) -> None:
        model = build_model(ModelConfig(architecture="local_global", context=400, channels=4, dropout=0.0))
        sequence = torch.rand(2, 4, 400)
        seen: dict[str, torch.Tensor] = {}
        model.local_body[0].register_forward_pre_hook(
            lambda _module, inputs: seen.__setitem__("local", inputs[0].detach())
        )
        model.global_stem.register_forward_pre_hook(
            lambda _module, inputs: seen.__setitem__("global", inputs[0].detach())
        )

        output = model(sequence)

        self.assertEqual(tuple(output.shape), (2,))
        torch.testing.assert_close(seen["local"], sequence[..., 160:240])
        torch.testing.assert_close(seen["global"], sequence)
        self.assertGreaterEqual(model.local_receptive_field, 80)
        self.assertGreaterEqual(model.receptive_field, 400)

    def test_local_global_model_uses_local_and_distant_bases(self) -> None:
        model = build_model(ModelConfig(architecture="local_global", context=400, channels=2, dropout=0.0))
        model.eval()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(0.1)
        sequence = torch.zeros(1, 4, 400)
        sequence[:, 0, :] = 1
        sequence.requires_grad_()

        model(sequence).sum().backward()

        self.assertGreater(sequence.grad[0, 0, 160].item(), 0)
        self.assertGreater(sequence.grad[0, 0, 0].item(), 0)

    def test_local_global_architecture_rejects_context_inside_local_window(self) -> None:
        with self.assertRaisesRegex(ValueError, "80 bp local window"):
            ModelConfig(architecture="local_global", context=80)

    def test_local_global_supports_long_contexts(self) -> None:
        for context in (2000, 10000):
            with self.subTest(context=context):
                model = build_model(
                    ModelConfig(architecture="local_global", context=context, channels=4, dropout=0.0)
                )
                sequence = torch.rand(2, 4, context)
                seen: dict[str, torch.Tensor] = {}
                model.local_body[0].register_forward_pre_hook(
                    lambda _module, inputs: seen.__setitem__("local", inputs[0].detach())
                )

                output = model(sequence)

                self.assertEqual(tuple(output.shape), (2,))
                start = (context - 80) // 2
                torch.testing.assert_close(seen["local"], sequence[..., start : start + 80])
                self.assertGreaterEqual(model.receptive_field, context)

    def test_local_global_checkpoint_reconstructs(self) -> None:
        config = ModelConfig(architecture="local_global", context=400, channels=4)
        original = build_model(config)
        restored_config = config_from_checkpoint({"model_config": config.to_dict()})
        restored = build_model(restored_config)

        restored.load_state_dict(original.state_dict())
        original.eval()
        restored.eval()
        self.assertEqual(restored_config, config)
        torch.testing.assert_close(restored(torch.zeros(2, 4, 400)), original(torch.zeros(2, 4, 400)))

    def test_deep_model_is_deeper_than_dilated_and_covers_context(self) -> None:
        shallow = build_model(ModelConfig(architecture="dilated", context=2000, channels=8))
        deep = build_model(ModelConfig(architecture="deep", context=2000, channels=8))
        shallow_convs = sum(1 for m in shallow.modules() if isinstance(m, torch.nn.Conv1d))
        deep_convs = sum(1 for m in deep.modules() if isinstance(m, torch.nn.Conv1d))

        self.assertGreater(deep_convs, 4 * shallow_convs)
        self.assertGreaterEqual(deep.receptive_field, 2000)
        self.assertEqual(tuple(deep(torch.zeros(2, 4, 2000)).shape), (2,))

    def test_capped_schedule_avoids_receptive_field_overshoot(self) -> None:
        uncapped = dilation_schedule(10000, 11)
        capped = dilation_schedule(10000, 11, cap=True)

        self.assertEqual(len(capped), len(uncapped))
        self.assertEqual(uncapped[-1], 4096)
        self.assertEqual(capped[-1], 900)
        self.assertGreaterEqual(receptive_field(11, capped), 10000)
        self.assertLess(receptive_field(11, capped), receptive_field(11, uncapped))

    def test_multi_scale_head_reads_every_stage(self) -> None:
        model = build_model(
            ModelConfig(architecture="deep", context=400, channels=4, units_per_stage=1, convs_per_unit=1)
        ).eval()
        seen: list[int] = []
        for stage in model.stages:
            stage.register_forward_hook(lambda *_args: seen.append(1))

        model(torch.zeros(2, 4, 400))

        self.assertEqual(len(seen), len(model.dilations))
        self.assertEqual(model.head.in_features, 4 * (1 + len(model.dilations)))

    def test_positional_channels_reach_the_stem(self) -> None:
        model = build_model(ModelConfig(architecture="deep", context=400, channels=4, positional_channels=5))
        seen: dict[str, torch.Tensor] = {}
        model.stem.register_forward_pre_hook(
            lambda _module, inputs: seen.__setitem__("x", inputs[0].detach())
        )

        model(torch.zeros(2, 4, 400))

        self.assertEqual(seen["x"].shape[1], 9)
        encoding = positional_features(400, 5, torch.device("cpu"), torch.float32)
        # Signed distance is zero at the junction and negative upstream.
        self.assertAlmostEqual(float(encoding[0, 200]), 0.0)
        self.assertLess(float(encoding[0, 0]), 0.0)

    def test_deep_model_supports_visible_context_masking(self) -> None:
        full = build_model(ModelConfig(architecture="deep", context=400, channels=4)).eval()
        masked = build_model(
            ModelConfig(architecture="deep", context=400, channels=4, visible_context=80)
        ).eval()
        masked.load_state_dict(full.state_dict())
        sequence = torch.rand(2, 4, 400)
        zeroed = sequence.clone()
        zeroed[..., :160] = 0
        zeroed[..., 240:] = 0

        with torch.no_grad():
            torch.testing.assert_close(masked(sequence), full(zeroed))

    def test_group_norm_is_independent_of_batch_composition(self) -> None:
        model = build_model(
            ModelConfig(architecture="deep", context=400, channels=8, norm="group", dropout=0.0)
        ).train()
        a = torch.rand(1, 4, 400)
        b = torch.rand(3, 4, 400)

        alone = model(a)
        together = model(torch.cat((a, b)))[:1]

        torch.testing.assert_close(alone, together)

    def test_deep_checkpoint_reconstructs(self) -> None:
        config = ModelConfig(architecture="deep", context=400, channels=4, positional_channels=3)
        original = build_model(config).eval()
        restored_config = config_from_checkpoint({"model_config": config.to_dict()})
        restored = build_model(restored_config).eval()

        restored.load_state_dict(original.state_dict())
        self.assertEqual(restored_config, config)
        with torch.no_grad():
            torch.testing.assert_close(restored(torch.zeros(2, 4, 400)), original(torch.zeros(2, 4, 400)))

    def test_legacy_configs_still_build_unchanged(self) -> None:
        # Checkpoints written before the deep options existed must still load.
        legacy = {"architecture": "dilated", "context": 400, "channels": 32, "kernel_size": 11,
                  "n_layers": 3, "dropout": 0.1, "visible_context": None}
        model = build_model(config_from_checkpoint({"model_config": legacy}))
        self.assertEqual(dilation_schedule(400, 11), (1, 2, 4, 8, 16, 32, 64, 128))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 26881)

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
