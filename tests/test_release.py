"""Check molecular features, data splits and model components."""

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Data

from downstream_finetune import load_splits
from FeatureDefine.FingerprintsFeature import getTSFMFingerprintsFeature
from Models import ProCAI
from Models.fusion import DualTokenSelfAttention
from pretrain_trfm import PositionalEncoding
from pretrains_data import transformer
from Tsfm_interface import Get_Atom_Feature
from Utils.load_utils import FP_CACHE_KEY, read_table, table_digest
from Utils.MolWithNotBondFeature import encode_bond_15, get_dynamic_node_feature
from Utils.safety_utils import init_weights
from Utils.Smiles2token import NewDic


class TestRelease(unittest.TestCase):
    def test_positions_follow_tokens_not_batch_slots(self):
        pe = PositionalEncoding(16, dropout=0.0)
        encoded = pe(torch.zeros(5, 3, 16))
        torch.testing.assert_close(encoded[:, 0], encoded[:, 2])
        self.assertFalse(torch.equal(encoded[0], encoded[1]))
        self.assertEqual(tuple(pe.pe.shape), (1, 5000, 16))

    def test_transformer_fingerprints(self):
        path = Path("model_weight/trfm_12_23000.pkl")
        if not path.is_file():
            self.skipTest("Install the weights archive to check SMILES-Transformer.")
        model = transformer(NewDic, path)
        with torch.no_grad():
            fp = getTSFMFingerprintsFeature(["CCO", "CCO", "CCN", "CCO"], model)
        self.assertEqual(tuple(fp.shape), (4, 1024))
        torch.testing.assert_close(fp[0], fp[3], atol=1e-5, rtol=1e-5)
        self.assertFalse(torch.allclose(fp[0], fp[2]))

    def test_atom_token_offsets(self):
        class PositionModel:
            def encode_one_all(self, tokens):
                return np.arange(len(tokens), dtype=np.float32).reshape(-1, 1, 1)

        rows = Get_Atom_Feature("ClC(Br)O", PositionModel())
        np.testing.assert_array_equal(rows[:4, 0], [1, 2, 4, 6])
        self.assertTrue((rows[4:] == 0).all())

    def test_bond_and_hybridization_categories(self):
        for i, (smiles, hybrid, length) in enumerate(
            [("CC", 3, 1.0), ("C=C", 2, 1.4), ("C#C", 1, 1.8), ("c1ccccc1", 2, 1.5)]
        ):
            mol = Chem.MolFromSmiles(smiles)
            node = get_dynamic_node_feature(mol)[0]
            self.assertEqual(len(node), 170)
            np.testing.assert_array_equal(node[153:160], np.eye(7)[hybrid])
            edge = encode_bond_15(mol.GetBondWithIdx(0))
            np.testing.assert_array_equal(edge[7:11], np.eye(4)[i])
            np.testing.assert_allclose(edge[11:13], [length, length**2])

    def test_identity_modulation_after_initialization(self):
        for cam in ["hierarchical_cam", "cam"]:
            model = ProCAI(hidden_dim=32, cam_method=cam)
            model.apply(init_weights)
            finals = [
                m[-1] for key, m in model.named_modules()
                if isinstance(m, torch.nn.Sequential) and ("gamma" in key or "beta" in key)
            ]
            self.assertEqual(len(finals), 20 if cam == "hierarchical_cam" else 12)
            for layer in finals:
                self.assertEqual(layer.weight.count_nonzero(), 0)
                self.assertEqual(layer.bias.count_nonzero(), 0)

    def test_dual_token_readout(self):
        layer = DualTokenSelfAttention(32).eval()
        a, b = torch.randn(2, 32), torch.randn(2, 32)
        tokens = torch.stack((a, b), dim=1)
        updated = layer.norm(tokens + layer.attention(tokens, tokens, tokens)[0])
        expected = layer.out((updated[:, 0] + updated[:, 1]) * 0.5)
        torch.testing.assert_close(layer(a, b), expected)

    def test_missing_labels_and_negative_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for dataset, content in [
                ("clintox", "a,b,smiles\n0,-1,CCO\n,1,CCN\n"),
                ("ESOL", "y,smiles\n-1,CCO\n"),
            ]:
                path = root / dataset / "raw" / (dataset + ".csv")
                path.parent.mkdir(parents=True)
                path.write_text(content, encoding="utf-8")
            _, y = read_table(root, "clintox")
            self.assertTrue(np.isnan(y[0, 1]) and np.isnan(y[1, 0]))
            self.assertEqual(read_table(root, "ESOL")[1][0, 0], -1)

    def test_stale_caches_and_split_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "ESOL"
            root = folder / "processed"
            root.mkdir(parents=True)
            csv = folder / "raw" / "ESOL.csv"
            csv.parent.mkdir()
            csv.write_text("y,smiles\n1,CCO\n2,CCN\n3,C1CC1\n4,C1CCC1\n", encoding="utf-8")
            smiles, _ = read_table(Path(tmp), "ESOL")
            graphs = [Data(id=torch.tensor([i]), smiles=s) for i, s in enumerate(smiles)]
            cache = dict(features=FP_CACHE_KEY, table_sha256=table_digest(csv), graphs=graphs)
            path = root / "procai_graphs.pt"
            split = dict(dataset="ESOL", train=[0, 1], valid=[2], test=[3])
            custom = root / "custom.json"
            custom.write_text(json.dumps(split), encoding="utf-8")
            args = Namespace(dataset_dir=Path(tmp), dataset="ESOL", split_file=custom,
                             fingerprints="both", wo_traditional_fp=[])
            torch.save(graphs, path)
            with self.assertRaisesRegex(ValueError, "Incompatible cached"):
                load_splits(args)
            torch.save(cache, path)
            self.assertEqual(len(load_splits(args)[0]["train"]), 2)
            split.update(train=[0, 2], valid=[1])
            custom.write_text(json.dumps(split), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Scaffold crosses"):
                load_splits(args)
            csv.write_text("y,smiles\n2,CCO\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Input table changed"):
                load_splits(args)


if __name__ == "__main__":
    unittest.main()
