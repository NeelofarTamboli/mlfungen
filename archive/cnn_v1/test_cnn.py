import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn

from archive.cnn_v1.compare_models import cnn_predictions
from archive.cnn_v1.cnn import (
    CNNCheckpointMetadata,
    SpliceCNN,
    reconstruct_checkpoint,
)
from archive.cnn_v1.train_cnn import main as train_cnn


class SpliceCNNTests(unittest.TestCase):
    def test_configured_receptive_fields_cover_contexts(self) -> None:
        self.assertGreaterEqual(SpliceCNN(context=80).receptive_field, 80)
        self.assertGreaterEqual(SpliceCNN(context=400).receptive_field, 400)

    def test_each_input_base_can_change_the_center_prediction(self) -> None:
        for context in (80, 400):
            with self.subTest(context=context):
                model = SpliceCNN(channels=1, context=context)
                for layer in model.modules():
                    if isinstance(layer, nn.Conv1d):
                        with torch.no_grad():
                            layer.weight.fill_(1)
                            if layer.in_channels == 4:
                                layer.weight[:, :, :] = torch.arange(1, 5).view(1, 4, 1)
                            if layer.bias is not None:
                                layer.bias.zero_()
                    elif isinstance(layer, nn.BatchNorm1d):
                        with torch.no_grad():
                            layer.weight.fill_(1)
                            layer.bias.zero_()
                            layer.running_mean.zero_()
                            layer.running_var.fill_(1)
                model.eval()

                inputs = torch.zeros(context + 1, 4, context)
                inputs[:, 0, :] = 1
                for position in range(context):
                    inputs[position + 1, 0, position] = 0
                    inputs[position + 1, 1, position] = 1
                with torch.no_grad():
                    logits = model(inputs)
                self.assertEqual(logits.shape, (context + 1,))
                self.assertTrue(torch.all(logits[1:] > logits[0]))

    def test_context_model_checks_input_shape(self) -> None:
        model = SpliceCNN(context=80)
        with self.assertRaisesRegex(ValueError, "does not match"):
            model(torch.zeros(2, 4, 400))
        with self.assertRaisesRegex(ValueError, "shape"):
            model(torch.zeros(2, 80))
        with self.assertRaisesRegex(ValueError, "cannot cover"):
            SpliceCNN(context=2000)

    def test_metadata_round_trip_reconstructs_full_context_model(self) -> None:
        model = SpliceCNN(context=400)
        metadata = CNNCheckpointMetadata(
            format_version=2,
            model_config=model.config,
            context=400,
            target="mean",
            receptive_field=model.receptive_field,
        )
        checkpoint = {"model_state": model.state_dict(), **metadata.to_dict()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(checkpoint, path)
            saved = torch.load(path, map_location="cpu", weights_only=True)
        context, restored = reconstruct_checkpoint(saved)
        self.assertEqual(context, 400)
        self.assertGreaterEqual(restored.receptive_field, 400)
        inputs = torch.randn(3, 4, 400)
        model.eval()
        restored.eval()
        with torch.no_grad():
            torch.testing.assert_close(restored(inputs), model(inputs))

    def test_metadata_free_checkpoint_keeps_historical_dense_model(self) -> None:
        historical = SpliceCNN()
        checkpoint = {
            "model_state": historical.state_dict(),
            "context": 400,
            "target": "mean",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "historical.pt"
            torch.save(checkpoint, path)
            saved = torch.load(path, map_location="cpu", weights_only=True)
        context, restored = reconstruct_checkpoint(saved)
        self.assertEqual(context, 400)
        self.assertIsNone(restored.config.context)
        self.assertEqual(restored.receptive_field, 31)
        inputs = torch.randn(3, 4, 400)
        historical.eval()
        restored.eval()
        with torch.no_grad():
            torch.testing.assert_close(restored(inputs), historical(inputs))

    def test_checkpoint_metadata_must_match_model_configuration(self) -> None:
        model = SpliceCNN(context=80)
        metadata = CNNCheckpointMetadata(
            format_version=2,
            model_config=model.config,
            context=80,
            target="mean",
            receptive_field=model.receptive_field,
        )
        checkpoint = {"model_state": model.state_dict(), **metadata.to_dict()}
        checkpoint["context"] = 400
        with self.assertRaisesRegex(ValueError, "does not match"):
            reconstruct_checkpoint(checkpoint)

    def test_checkpoint_state_load_is_strict(self) -> None:
        model = SpliceCNN(context=80)
        metadata = CNNCheckpointMetadata(
            format_version=2,
            model_config=model.config,
            context=80,
            target="mean",
            receptive_field=model.receptive_field,
        )
        state = model.state_dict()
        state.pop(next(iter(state)))
        checkpoint = {"model_state": state, **metadata.to_dict()}
        with self.assertRaises(RuntimeError):
            reconstruct_checkpoint(checkpoint)

    def test_checkpoint_root_must_be_a_mapping(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be a mapping"):
            reconstruct_checkpoint([])

    def test_comparison_loads_both_checkpoint_generations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sequences = root / "sequences.npy"
            np.save(sequences, np.zeros((2, 400), dtype=np.uint8))

            full_context = SpliceCNN(context=80)
            full_metadata = CNNCheckpointMetadata(
                format_version=2,
                model_config=full_context.config,
                context=80,
                target="mean",
                receptive_field=full_context.receptive_field,
            )
            full_path = root / "full_context.pt"
            torch.save(
                {"model_state": full_context.state_dict(), **full_metadata.to_dict()},
                full_path,
            )
            full_column, full_predictions = cnn_predictions(full_path, sequences)
            self.assertEqual(full_column, "prediction_cnn_80bp_full_context")

            historical = SpliceCNN()
            historical_path = root / "historical.pt"
            torch.save(
                {
                    "model_state": historical.state_dict(),
                    "context": 80,
                    "target": "mean",
                },
                historical_path,
            )
            old_column, old_predictions = cnn_predictions(historical_path, sequences)
            self.assertEqual(old_column, "prediction_cnn_80bp")
            self.assertEqual(full_predictions.shape, (2,))
            self.assertEqual(old_predictions.shape, (2,))
            self.assertTrue(np.isfinite(full_predictions).all())
            self.assertTrue(np.isfinite(old_predictions).all())

    def test_training_saves_full_context_metadata_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sites = root / "sites.tsv"
            sequences = root / "sequences.npy"
            output = root / "custom.pt"
            pd.DataFrame(
                {
                    "usage_rep1": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                    "usage_rep2": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
                    "split": ["train", "train", "validation", "validation", "test", "test"],
                }
            ).to_csv(sites, sep="\t", index=False)
            np.save(sequences, np.zeros((6, 80), dtype=np.uint8))
            arguments = [
                "train_cnn",
                "--sites",
                str(sites),
                "--sequences",
                str(sequences),
                "--context",
                "80",
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--out",
                str(output),
            ]
            with patch("sys.argv", arguments), contextlib.redirect_stdout(io.StringIO()):
                train_cnn()

            saved = torch.load(output, map_location="cpu", weights_only=True)
            self.assertEqual(saved["model_config"]["context"], 80)
            self.assertGreaterEqual(saved["receptive_field"], 80)
            context, model = reconstruct_checkpoint(saved)
            self.assertEqual(context, 80)
            self.assertGreaterEqual(model.receptive_field, 80)
            summary = json.loads(output.with_suffix(".json").read_text())
            self.assertEqual(summary["model_config"], saved["model_config"])
            self.assertGreaterEqual(summary["receptive_field"], 80)


if __name__ == "__main__":
    unittest.main()
