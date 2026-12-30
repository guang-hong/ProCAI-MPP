"""Offline checks for dataset configuration, imports, split handling and conformer ordering."""

import contextlib
import gzip
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import torch

from generate_finetune_conformer import generate
from prepare_data import collect, from_archive, install
from run_finetune import parse_arguments
from Utils.load_utils import TASKS
from Utils.ogb_data import MANIFEST, TABLE, ogb_split


class WorkflowTests(unittest.TestCase):
    def test_all_dataset_defaults_and_overrides(self):
        self.assertEqual(set(MANIFEST), set(TASKS))
        for dataset in TASKS:
            args = parse_arguments(["--dataset", dataset])
            self.assertEqual(args.config.stem, dataset)
            self.assertEqual((args.epoch, args.batch_size, args.iterate), (100, 32, 5))
            self.assertEqual((args.lr_1d_feat, args.lr_2d_feat, args.lr_pred), (1e-4,) * 3)
            self.assertFalse(args.ogb_split)
        args = parse_arguments(["--config", "configs/BBBP.yaml", "--epoch", "2", "--ogb_split"])
        self.assertEqual((args.dataset, args.epoch, args.ogb_split), ("BBBP", 2, True))

    def test_custom_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trial.yaml"
            path.write_text("dataset: BACE\ntrain:\n  epoch: 3\n  batch_size: 8\n", encoding="utf-8")
            args = parse_arguments(["--config", str(path), "--batch_size", "16"])
            self.assertEqual((args.dataset, args.epoch, args.batch_size), ("BACE", 3, 16))
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_arguments(["--config", str(path), "--dataset", "BBBP"])
                for key in ["epoch: 0", "epochs: 5", "lr_pred: -1"]:
                    path.write_text(f"dataset: ESOL\ntrain:\n  {key}\n", encoding="utf-8")
                    with self.assertRaises(SystemExit):
                        parse_arguments(["--config", str(path)])

    def test_split_options_are_exclusive(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_arguments(["--ogb_split", "--split_file", "split.json"])

    def test_ogb_import_and_retained_ids(self):
        rows = {TABLE: "y,smiles\n1,CCO\n0,CCN\n1,C1CC1\n0,C1CCC1\n",
                "split/scaffold/train.csv.gz": "0\n1\n",
                "split/scaffold/valid.csv.gz": "2\n",
                "split/scaffold/test.csv.gz": "3\n"}
        payload = {k: gzip.compress(v.encode()) for k, v in rows.items()}
        digests = {k: hashlib.sha256(v).hexdigest() for k, v in payload.items()}
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            for key, value in payload.items():
                archive.writestr("bbbp/" + key, value)
        raw = buf.getvalue()
        entry = dict(archive=hashlib.sha256(raw).hexdigest(), files=digests)
        with patch.dict(MANIFEST, {"BBBP": entry}), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bbbp.zip").write_bytes(raw)
            install(root, "BBBP", collect("BBBP", root))
            install(root, "BBBP", collect("BBBP", root))
            split = ogb_split(root / "BBBP", "BBBP", digests[TABLE], {0, 2, 3})
            self.assertEqual((split["train"], split["valid"], split["test"]), ([0], [2], [3]))
            self.assertEqual(split["skipped"], [1])
            with self.assertRaises(ValueError):
                ogb_split(root / "BBBP", "BBBP", "other", {0, 2, 3})
            with self.assertRaises(ValueError):
                from_archive("BBBP", raw + b"x")
            target = root / "BBBP" / TABLE
            target.write_bytes(b"user data")
            with self.assertRaises(FileExistsError):
                install(root, "BBBP", payload)
            self.assertEqual(target.read_bytes(), b"user data")

    def test_parallel_conformer_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "ESOL" / "raw"
            folder.mkdir(parents=True)
            (folder / "ESOL.csv").write_text("y,smiles\n1,CCO\n2,CCN\n3,C1CC1\n", encoding="utf-8")
            args = Namespace(dataset="ESOL", dataset_dir=root, seed=42, max_attempts=20, workers=1)
            out = root / "ESOL" / "processed"
            saved = []

            def capture(value, *args, **kwargs):
                saved.append(value)

            with patch("generate_finetune_conformer.pickle.dump", side_effect=capture):
                generate(args)
                args.workers = 2
                generate(args)
            self.assertEqual(saved[1], saved[3])
            for left, right in zip(saved[0], saved[2]):
                torch.testing.assert_close(left, right)
            self.assertEqual(json.loads((out / "conformer_settings.json").read_text())["workers"], 2)
