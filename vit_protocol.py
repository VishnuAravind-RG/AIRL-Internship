"""Build a reviewable CIFAR-10 training script from Q1 without running the notebook."""
import argparse
import ast
import inspect
import json
import random
from pathlib import Path


def split(labels, seed, per_class):
    """Return disjoint indices and the training majority class (lowest ID on ties)."""
    rng = random.Random(seed)
    groups = [[] for _ in range(10)]
    for index, label in enumerate(labels):
        if type(label) is not int or not 0 <= label < 10:
            raise ValueError(f"Invalid CIFAR-10 label at row {index}")
        groups[label].append(index)
    if per_class < 1 or min(map(len, groups)) <= per_class:
        raise ValueError("Each class needs validation examples and at least one training example")
    train, validation = [], []
    for group in groups:
        rng.shuffle(group)
        validation.extend(group[:per_class])
        train.extend(group[per_class:])
    return train, validation, max(range(10), key=lambda c: len(groups[c]))


def evaluate(batches, majority):
    """Consume (labels, predictions) batches once, keeping only a 10x10 matrix."""
    from itertools import zip_longest

    if type(majority) is not int or not 0 <= majority < 10:
        raise ValueError("Expected a training majority class in 0..9")
    matrix = [[0] * 10 for _ in range(10)]
    for labels, predictions in batches:
        for actual, predicted in zip_longest(labels, predictions):
            if actual is None or predicted is None:
                raise ValueError("Missing label or prediction in evaluation batch")
            if any(type(x) is not int or not 0 <= x < 10 for x in (actual, predicted)):
                raise ValueError("Expected integer CIFAR-10 class IDs in 0..9")
            matrix[actual][predicted] += 1
    sizes = list(map(sum, matrix))
    count = sum(sizes)
    if not count:
        raise ValueError("No examples to evaluate")
    recalls = [100 * matrix[i][i] / n if n else None for i, n in enumerate(sizes)]
    present = [v for v in recalls if v is not None]
    return dict(samples=count, confusion=matrix, support=sizes, recall_pct=recalls,
                accuracy_pct=100 * sum(row[i] for i, row in enumerate(matrix)) / count,
                balanced_accuracy_pct=sum(present) / len(present),
                majority_class=majority, baseline_pct=100 * sizes[majority] / count)


def predict_batches(model, loader, device):
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            if not torch.isfinite(logits).all().item():
                raise ValueError("Non-finite test logits")
            yield labels.tolist(), logits.argmax(dim=1).cpu().tolist()


def run(config, seed):
    """Generated script entry point. Uses the notebook's model and epoch functions."""
    import copy
    from torch.utils.data import Subset

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    clean = transforms.Compose([transforms.ToTensor(), normalize])
    augment = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10), transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
        transforms.ToTensor(), normalize,
    ])
    data = torchvision.datasets.CIFAR10('./data', train=True, transform=augment, download=False)
    train, valid, majority = split(data.targets, seed, 500)
    validation = copy.copy(data)
    validation.transform = clean
    batch = config['batch_size']
    training = DataLoader(Subset(data, train), batch_size=batch, shuffle=True,
                          generator=torch.Generator().manual_seed(seed))
    held_out = DataLoader(Subset(validation, valid), batch_size=batch)
    print(f"seed={seed} training={len(train)} validation={len(valid)} config={config}")
    model = VisionTransformer(config).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    schedule = get_cosine_schedule_with_warmup(
        optimizer, len(training) * config['warmup_epochs'], len(training) * config['epochs'])
    best = -1
    for epoch in range(config['epochs']):
        train_epoch(model, training, optimizer, schedule, device, epoch, config['epochs'])
        score = test_epoch(model, held_out, device)
        if not 0 <= score <= 100:
            raise ValueError("Invalid validation accuracy")
        print(f"Epoch {epoch + 1} validation {score:.2f}%")
        if score > best:
            best, selected = score, epoch + 1
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(weights)
    test = torchvision.datasets.CIFAR10('./data', train=False, transform=clean, download=False)
    report = evaluate(predict_batches(model, DataLoader(test, batch_size=batch), device), majority)
    report.update(seed=seed, selected_epoch=selected, validation_pct=best)
    print(json.dumps(report, sort_keys=True))


def build(notebook, seed):
    cells = json.loads(Path(notebook).read_text(encoding="utf-8"))["cells"]
    source = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    tree = ast.parse(source)
    required = {"VisionTransformer", "train_epoch", "test_epoch",
                "get_cosine_schedule_with_warmup", "main"}
    definitions = {n.name: n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    if not required <= definitions.keys():
        raise ValueError("Missing Q1 definitions. Check the notebook version.")
    configs = [ast.literal_eval(n.value) for n in definitions["main"].body
               if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "config"
                                                    for t in n.targets)]
    if len(configs) != 1 or configs[0].get("num_classes") != 10:
        raise ValueError("Expected one literal CIFAR-10 config in main")
    parts = ["# Derived from the AIRL Q1 notebook. Review before running.", "import random", "import json"]
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef)) or (
                isinstance(node, ast.FunctionDef) and node.name in required - {"main"}):
            parts.append(ast.get_source_segment(source, node))
    parts.extend([inspect.getsource(split), inspect.getsource(evaluate),
                  inspect.getsource(predict_batches), inspect.getsource(run),
                  f"if __name__ == '__main__':\n    run({configs[0]!r}, {seed})\n"])
    script = "\n\n".join(parts)
    compile(script, "vit_run.py", "exec")
    return script


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="New Python file for the training run")
    parser.add_argument("--demo-report", action="store_true", help="Score five synthetic predictions")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be in 0..4294967295")
    try:
        script = build("q1.ipynb", args.seed)
        train, valid, baseline = split(list(range(10)) * 4, args.seed, 1)
        print(f"Q1 compiled. Synthetic split: {len(train)} train, {len(valid)} validation, "
              f"majority class {baseline}")
        if args.demo_report:
            fixture = [([0, 0, 0], [0, 0, 1]), ([1, 2], [1, 1])]
            print(json.dumps(evaluate(fixture, baseline), sort_keys=True))
        if args.output:
            with args.output.open("x", encoding="utf-8") as out:
                out.write(script)
    except (OSError, SyntaxError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
