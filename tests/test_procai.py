"""Small CPU checks. No external dataset or download required."""

import argparse
import unittest
from pathlib import Path

import torch
from torch_geometric.data import Batch

from config import add_encoder_options, checkpoint_name
from data_process import MoleculeData
from downstream_finetune import metric
from finetune.splitters import scaffold_split
from Models import ProCAI, ProCAIMPP
from Models.decoder import PretrainingHeads
from Utils.loss_util import FinetuneLoss


def graph(n):
    idx = torch.arange(n)
    return MoleculeData(
        num_nodes=n,
        static_x=torch.randn(n, 92),
        dynamic_x=torch.randn(n, 170),
        pos=torch.randn(n, 3),
        edge_index=torch.stack((idx, idx.roll(1))),
        edge_attr=torch.randn(n, 21),
        fg_mask=torch.randint(2, (n, 4)).float(),
        mask_idx=torch.tensor([1]),
        fingerprint=torch.randn(1, 3537),
    )


class TestProCAI(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.batch = Batch.from_data_list([graph(8), graph(10)])

    def test_mask_offsets_and_auxiliary_heads(self):
        b = self.batch
        self.assertEqual(b.mask_idx.tolist(), [1, 9])
        encoder = ProCAI(hidden_dim=32)
        z, atoms = encoder(b.static_x, b.dynamic_x, b.pos, b.edge_attr, b.edge_index, b.batch, b.fg_mask)
        outputs = PretrainingHeads(out_dim=32)(z, atoms, b.mask_idx)
        self.assertEqual(tuple(outputs["pred_noise"].shape), (18, 3))
        self.assertEqual(tuple(outputs["pred_element"].shape), (2, 118))
        self.assertEqual(tuple(outputs["pred_physchem"].shape), (2, 4))

    def test_predictor_and_gradients(self):
        model = ProCAIMPP(2, encoder=ProCAI(hidden_dim=32))
        logits = model(self.batch)
        self.assertEqual(tuple(logits.shape), (2, 2))
        loss, n = FinetuneLoss("cla", 2, criterion_type="bce")(
            logits, torch.tensor([[0, float("nan")], [1, 0]])
        )
        self.assertEqual(n, 3)
        loss.backward()
        for component in [model.model_1d, model.model_2d, model.fusion_module, model.graph_pred_linear]:
            self.assertTrue(
                any(p.grad is not None and p.grad.abs().sum() > 0 for p in component.parameters())
            )

    def test_fusion_options(self):
        for name in ("concat", "attention", "multiHeadAttention", "gating", "dualTokenSelfAttention"):
            with self.subTest(fusion=name), torch.no_grad():
                model = ProCAIMPP(1, encoder=ProCAI(hidden_dim=32), fusion=name).eval()
                self.assertTrue(torch.isfinite(model(self.batch)).all())

    def test_scaffold_groups(self):
        smiles = "CCO CCN CCC c1ccccc1 Cc1ccccc1 c1ccncc1 C1CC1 C1CCC1 C1CCCC1 C1CCCCC1".split()
        split = scaffold_split(smiles)
        self.assertEqual(sorted(sum(split.values(), [])), list(range(10)))
        self.assertTrue(any(3 in ids and 4 in ids for ids in split.values()))

    def test_metrics(self):
        scores = torch.tensor([[0.0], [0.0], [3.0]])
        self.assertAlmostEqual(metric(scores, torch.zeros_like(scores), True), 3**0.5, places=5)
        self.assertEqual(metric(scores, torch.tensor([[0.0], [float("nan")], [1.0]]), False), 1.0)

    def test_checkpoint_name_and_manifest(self):
        parser = argparse.ArgumentParser()
        add_encoder_options(parser)
        expected = "ProCAI_pham16_asgrg_hierarchical_cam_2_as_sg_phy.pth"
        for flags in ([], ["--model_2d", "ProCAI"], ["--model_2d_type", "procai"]):
            args = parser.parse_args(flags)
            self.assertEqual(args.model_2d, "ProCAI")
            self.assertEqual(checkpoint_name(args), expected)
        root = Path(__file__).resolve().parents[1]
        manifest = (root / "weights.sha256").read_text(encoding="utf-8")
        self.assertIn("model_weight/" + expected, [line.split()[1] for line in manifest.splitlines()])
        weights = root / "model_weight"
        if weights.is_dir():
            for file in weights.iterdir():
                if file.name.lower() == expected.lower():
                    self.assertEqual(file.name, expected)

    def test_released_encoder(self):
        parser = argparse.ArgumentParser()
        add_encoder_options(parser)
        path = Path("model_weight") / checkpoint_name(parser.parse_args([]))
        if not path.exists():
            self.skipTest("Install the weights archive to check the full-size encoder.")
        model = ProCAIMPP(1).eval()
        model.from_pretrained(path)
        with torch.no_grad():
            self.assertTrue(torch.isfinite(model(self.batch)).all())


if __name__ == "__main__":
    unittest.main()
