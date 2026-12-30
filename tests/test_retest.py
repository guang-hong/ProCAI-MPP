"""Test random seeds, evaluation order, saved weights and score aggregation."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from rdkit import Chem

import downstream_finetune as train
from finetune.loader import mol_to_graph_data_obj_simple
from run_finetune import parse_arguments
from Utils.load_utils import TASKS


class TestValidationRetest(unittest.TestCase):
    def test_all_datasets_default_to_random_seeds(self):
        for name in TASKS:
            args = parse_arguments(["--dataset", name])
            self.assertEqual(args.seed_mode, "random")
            seeds = train.resolve_seeds(args)
            self.assertEqual(len(seeds), 5)
            self.assertEqual(len(set(seeds)), 5)
            self.assertTrue(all(0 <= n < 2**32 for n in seeds))

    def test_manual_seeds(self):
        args = parse_arguments(["--seed", "0", "--iterate", "3"])
        self.assertEqual(train.resolve_seeds(args), [0, 1, 2])
        args = parse_arguments(["--seeds", "57", "13", "--iterate", "8"])
        self.assertEqual(train.resolve_seeds(args), [57, 13])
        self.assertEqual(args.iterate, 2)
        for flags in (["--seeds", "8", "8"], ["--seed", "-1"], ["--seed", str(2**32 - 1)]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_arguments(flags)

    def test_classification_keeps_first_maximum_even_if_test_improves(self):
        self.check_selection("BACE", [0.88, 0.88, 0.79], [0.65, 0.89, 0.97], best_epoch=1)

    def test_regression_selects_minimum_even_if_another_test_is_lower(self):
        self.check_selection("Freesolv", [0.98, 0.61, 0.82], [0.25, 0.83, 0.91], best_epoch=2)

    def test_one_epoch_still_retests(self):
        self.check_selection("BACE", [0.61], [0.85], best_epoch=1)

    def check_selection(self, dataset, validation, tests, best_epoch):
        args = parse_arguments([
            "--dataset", dataset, "--device", "cpu", "--not_pretrain", "--hidden_dim", "32",
            "--epoch", str(len(validation)),
        ])
        graphs = []
        for i, s in enumerate(["CCO", "CCN"]):
            g = mol_to_graph_data_obj_simple(Chem.MolFromSmiles(s), torch.eye(3))
            g.y = torch.tensor([[float(i)]])
            g.fingerprint = torch.full((1, 8), float(i))
            graphs.append(g)
        parts = {"train": graphs, "valid": [graphs[0]], "test": [graphs[1]]}
        calls, states = [], []
        # A distinct retest value exposes accidental reuse of any logged score.
        scores = iter([v for pair in zip(validation, tests) for v in pair] + [0.73])

        def evaluate(model, loader, device, regression):
            model.eval()
            calls.append("valid" if loader.dataset is parts["valid"] else "test")
            states.append(model.graph_pred_linear[-1].weight.detach().clone())
            return next(scores)

        with tempfile.TemporaryDirectory() as tmp, patch.object(train, "evaluate", side_effect=evaluate):
            run = train.train_one_seed(args, parts, 11, Path(tmp))
            saved = torch.load(Path(tmp) / "seed_11.pth", map_location="cpu", weights_only=True)
            with (Path(tmp) / "seed_11.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(calls, ["valid", "test"] * len(validation) + ["test"])
        selected = states[2 * (best_epoch - 1)]
        if best_epoch != len(validation):
            self.assertFalse(torch.equal(selected, states[-2]))
        torch.testing.assert_close(selected, states[-1])
        torch.testing.assert_close(saved["graph_pred_linear.3.weight"], selected)
        self.assertEqual([float(row["test_metric"]) for row in rows], tests)
        self.assertEqual([float(row["valid_metric"]) for row in rows], validation)
        expected = dict(seed=11, best_epoch=best_epoch, validation=validation[best_epoch - 1], test=0.73)
        self.assertEqual(run, expected)

    def test_summary_uses_only_retests_and_records_drawn_seeds(self):
        def run(args, partitions, seed, output):
            return dict(seed=seed, best_epoch=1, validation=1.2, test=seed / 10)

        with tempfile.TemporaryDirectory() as tmp:
            args = parse_arguments(["--epoch", "1", "--iterate", "2", "--output_dir", tmp, "--device", "cpu"])
            with patch.object(train, "load_splits", return_value=({}, {})), \
                    patch.object(train, "SystemRandom") as rng, patch.object(train, "train_one_seed", run):
                rng.return_value.sample.return_value = [21, 31]
                train.main(args)
            out = next((Path(tmp) / "ESOL").iterdir())
            config = json.loads((out / "config.json").read_text(encoding="utf-8"))
            result = json.loads((out / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(config["seeds"], [21, 31])
        self.assertEqual(result["evaluation_protocol"], "best_validation_retest")
        self.assertEqual([r["seed"] for r in result["runs"]], [21, 31])
        self.assertAlmostEqual(result["mean"], 2.6)
        self.assertAlmostEqual(result["std"], 0.5)
