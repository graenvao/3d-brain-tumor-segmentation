import json, sys, tempfile, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from metrics import normalise_labels, region_metrics
from postprocess import remove_small_components, threshold_labels
from provenance import load_verified_sidecar, write_sidecar
from splits import cases_for, load_splits, validate_splits

class Splits(unittest.TestCase):
    def test_manifest_disjoint(self):
        s = load_splits(Path(__file__).parents[1] / "splits.json")
        self.assertEqual(s["train"], ["BraTS20_Training_367", "BraTS20_Training_368"])
        self.assertEqual(s["checkpoint_selection"], ["BraTS20_Training_369"])
    def test_overlap_rejected(self):
        with self.assertRaises(ValueError):
            validate_splits({"train": ["A"], "checkpoint_selection": ["A"], "test": []})
    def test_empty_role_no_fallback(self):
        with self.assertRaises(ValueError):
            cases_for({"train": ["A"], "checkpoint_selection": [], "test": []}, "test")

class Metrics(unittest.TestCase):
    def test_label4_remapped_and_unknown_rejected(self):
        self.assertEqual(normalise_labels(np.array([0, 4])).tolist(), [0, 3])
        with self.assertRaises(ValueError): normalise_labels(np.array([7]))
    def test_perfect_and_regions(self):
        ref = np.zeros((5, 5, 5), int); ref[1:3, 1:3, 1:3] = 2; ref[2, 2, 2] = 4
        m = region_metrics(ref, ref)
        self.assertEqual(m["WT"]["dice"], 1.0); self.assertEqual(m["ET"]["dice"], 1.0)
        self.assertEqual(m["WT"]["hd95_mm"], 0.0)
    def test_empty_policy(self):
        z = np.zeros((3, 3, 3), int); one = z.copy(); one[1, 1, 1] = 1
        self.assertEqual(region_metrics(z, z)["WT"]["dice"], 1.0)
        m = region_metrics(one, z)["WT"]
        self.assertEqual(m["dice"], 0.0); self.assertIsNone(m["hd95_mm"])
    def test_volume_and_hd95_spacing(self):
        ref = np.zeros((5, 5, 5), int); ref[2, 2, 2] = 1
        pred = np.zeros_like(ref); pred[2, 2, 3] = 1
        m = region_metrics(pred, ref, spacing=(1, 1, 2))["WT"]
        self.assertAlmostEqual(m["hd95_mm"], 2.0)
        self.assertAlmostEqual(m["ref_volume_cm3"], 0.002)

class Postprocess(unittest.TestCase):
    def test_small_components_removed(self):
        a = np.zeros((6, 6, 6), np.uint8); a[0, 0, 0] = 1; a[2:5, 2:5, 2:5] = 2
        out = remove_small_components(a, min_voxels=10)
        self.assertEqual(out[0, 0, 0], 0); self.assertTrue((out[2:5, 2:5, 2:5] == 2).all())
    def test_threshold(self):
        probs = np.array([[[0.4]], [[0.6]]])  # class1 wins but check <=thr path below
        self.assertEqual(threshold_labels(probs, 0.5)[0, 0], 1)
        probs2 = np.array([[[0.5]], [[0.5]]])
        self.assertEqual(threshold_labels(probs2, 0.5)[0, 0], 0)

class Provenance(unittest.TestCase):
    def test_hash_binding_and_stale_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); ck = d / "m.pth"; pr = d / "p.npy"; sc = d / "s.json"
            ck.write_bytes(b"weights"); pr.write_bytes(b"pred")
            write_sidecar(sc, case="X", split_role="checkpoint_selection", checkpoint=ck,
                          prediction=pr, postprocessing={}, metrics={"WT": {"dice": 0.5}})
            self.assertIsNotNone(load_verified_sidecar(sc, pr))
            pr.write_bytes(b"changed")
            self.assertIsNone(load_verified_sidecar(sc, pr))

if __name__ == "__main__":
    unittest.main()
