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


class Evaluation(unittest.TestCase):
    def test_synthetic_report(self):
        from vit_protocol import evaluate
        data = [([0, 0, 0], [0, 0, 1]), ([1, 2], [1, 1])]
        result = evaluate(iter(data), 0)
        self.assertEqual(result['accuracy_pct'], 60)
        self.assertEqual(result['baseline_pct'], 60)
        self.assertAlmostEqual(result['balanced_accuracy_pct'], 500/9)
        self.assertEqual(result['confusion'][2][1], 1)
        self.assertEqual(result['recall_pct'][2:], [0] + [None]*7)
        self.assertEqual(evaluate(data, 2)['baseline_pct'], 20)

    def test_bad_batches(self):
        from vit_protocol import evaluate
        for data in ([], [([0], [])], [([], [0])], [([True], [1])], [([0], [10])]):
            with self.assertRaises(ValueError):
                evaluate(data, 0)

    def test_generated_evaluation(self):
        import ast
        tree = ast.parse(build('q1.ipynb', 42))
        functions = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertTrue({'evaluate', 'predict_batches'} <= functions)
        self.assertEqual(sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                             and n.func.id == 'predict_batches' for n in ast.walk(tree)), 1)
