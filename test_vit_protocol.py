import unittest
from vit_protocol import build, split


class Protocol(unittest.TestCase):
    def test_disjoint_and_balanced(self):
        labels = list(range(10)) * 5 + [7]
        train, valid, majority = split(labels, 42, 2)
        self.assertEqual(sorted(train + valid), list(range(len(labels))))
        self.assertEqual(sorted(labels[i] for i in valid), sorted(list(range(10)) * 2))
        self.assertEqual(majority, 7)
        self.assertEqual(valid, split(labels, 42, 2)[1])
        self.assertNotEqual(valid, split(labels, 43, 2)[1])

    def test_invalid_or_sparse(self):
        for labels in ([], list(range(10)), [10], [-1], [True]):
            with self.assertRaises(ValueError):
                split(labels, 42, 1)

    def test_actual_notebook_contract(self):
        script = build("q1.ipynb", 42)
        self.assertEqual(script, build("q1.ipynb", 42))
        self.assertNotIn("torch.load", script)
        self.assertNotIn("download=True", script)
        self.assertIn("class VisionTransformer", script)
        self.assertEqual(script.count("train=False"), 1)
        self.assertLess(script.index("model.load_state_dict(weights)"), script.index("train=False"))
