"""Evaluate symptom-only estimates of expected marginal F1 on blocked splits."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

from data import load_data
from neural_experiment import make_targets

ROOT = Path(__file__).resolve().parent


def signature_design(features, symptoms, vectors):
    ids = sorted(features)
    keys = sorted({tuple(sorted(features[u])) for u in ids})
    index = {key: i for i, key in enumerate(keys)}
    groups = np.asarray([index[tuple(sorted(features[u]))] for u in ids])
    onehot = np.zeros((len(keys), len(symptoms)), dtype=np.float32)
    dense = np.zeros((len(keys), vectors.shape[1]), dtype=np.float32)
    for i, key in enumerate(keys):
        onehot[i, list(key)] = 1
        dense[i] = vectors[list(key)].mean(axis=0)
    size = onehot.sum(axis=1, keepdims=True)
    dense /= np.maximum(np.linalg.norm(dense, axis=1, keepdims=True), 1e-8)
    return groups, onehot, dense, size


def fold_statistics(groups, labels, train, items, group_count):
    y = make_targets(labels, train, items)
    f1_weight = 2 / (5 + y.sum(axis=1))
    count = np.bincount(groups[train], minlength=group_count).astype(np.float32)
    target = np.zeros((group_count, items), dtype=np.float32)
    np.add.at(target, groups[train], y * f1_weight[:, None])
    return target, count


def design(onehot, dense, size, train_count):
    # RBF basis shared by different symptom combinations, as well as explicit symptom IDs.
    model = MiniBatchKMeans(n_clusters=96, batch_size=512, n_init=3, random_state=2026)
    model.fit(dense[train_count > 0], sample_weight=np.sqrt(train_count[train_count > 0]))
    distances = model.transform(dense) ** 2
    radial = np.exp(-distances / 0.20).astype(np.float32)
    # Common symptom pairs use partial pooling through the same ridge estimator.
    pair_count = onehot.T @ (onehot * train_count[:, None])
    a, b = np.where(np.triu(pair_count >= 18, k=1))
    pairs = onehot[:, a] * onehot[:, b]
    return np.concatenate((np.ones_like(size) * 3, onehot / size ** 0.25,
                           dense, radial, 0.7 * pairs), axis=1)


def ridge_candidates(x, target, count):
    gram = x.T @ (x * count[:, None])
    rhs = x.T @ target
    identity = np.eye(x.shape[1], dtype=x.dtype)
    g = np.flatnonzero(count > 0)
    for penalty in (5.0, 20.0, 80.0):
        coef = cho_solve(cho_factor(gram + penalty * identity), rhs)
        base = x @ coef
        for shrink in (25, 100, 400):
            values = base.copy()
            values[g] += (target[g] - count[g, None] * base[g]) / (count[g, None] + shrink)
            yield f'ridge_{penalty:g}_{shrink}', values


def grouped_neural(x, target, count, predict_groups, seed=2027):
    # Averaging identical inputs gives the exact aggregate weighted BCE objective.
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    active = count > 0
    train_x = torch.from_numpy(x[active])
    train_y = torch.from_numpy(target[active] / count[active, None])
    n = torch.from_numpy(count[active])
    query = torch.from_numpy(x[predict_groups])
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 192), torch.nn.LayerNorm(192),
                              torch.nn.GELU(), torch.nn.Dropout(0.10),
                              torch.nn.Linear(192, target.shape[1]))
    with torch.no_grad():
        prior = torch.from_numpy(target.sum(axis=0) / count.sum())
        net[-1].bias.copy_(torch.logit(prior.clamp(1e-5, 0.99)))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.001)
    total = float(n.sum())
    snapshots = []
    for epoch in range(1, 31):
        net.train()
        batches = np.array_split(rng.permutation(len(train_x)), int(np.ceil(len(train_x) / 256)))
        for batch in batches:
            opt.zero_grad(set_to_none=True)
            logits = net(train_x[batch])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, train_y[batch], reduction='none').mean(1)
            (loss * n[batch]).sum().mul(len(batches) / total).backward()
            opt.step()
        if epoch in (7, 10, 13, 16, 19, 22, 25, 28, 30):
            net.eval()
            with torch.no_grad():
                snapshots.append(net(query).sigmoid().numpy())
    yield 'neural_group_early', np.mean(snapshots[:4], axis=0)
    yield 'neural_group_all', np.mean(snapshots, axis=0)


def candidates(groups, onehot, semantic, size, labels, train, query, items):
    target, count = fold_statistics(groups, labels, train, items, len(onehot))
    x = design(onehot, semantic, size, count)
    predict_groups, inverse = np.unique(groups[query], return_inverse=True)
    ridge = {}
    for name, values in ridge_candidates(x, target, count):
        ridge[name] = values[predict_groups]
        yield name, ridge[name][inverse]
    for name, values in grouped_neural(x, target, count, predict_groups):
        yield name, values[inverse]
        yield f'{name}_blend', (0.65 * values + 0.35 * ridge['ridge_20_100'])[inverse]


def top5(scores):
    return np.argsort(-scores, axis=1, kind='stable')[:, :5]


def f1_rows(scores, target):
    return (2 * np.take_along_axis(target, top5(scores), axis=1).sum(axis=1)
            / (5 + target.sum(axis=1)))


def f1(scores, target):
    return float(f1_rows(scores, target).mean())


def normalize(values):
    return (values - values.mean(axis=1, keepdims=True)) / np.maximum(1e-8, values.std(axis=1, keepdims=True))


def make_dataset():
    features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    vectors = np.load(ROOT / 'features' / 'symptom_bge.npz', allow_pickle=False)['vectors'].astype(np.float32)
    return labels, test, herbs, signature_design(features, symptoms, vectors)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'v5_diagnostics')
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=False)
    torch.set_num_threads(3)
    labels, test, herbs, design_data = make_dataset()
    ids = np.asarray(sorted(labels))
    validation = {}
    with threadpool_limits(limits=3):
        for start, end in ((0.55, 0.70), (0.70, 0.85), (0.85, 1.0), (0.80, 1.0)):
            train, query = ids[:round(len(ids) * start)], ids[round(len(ids) * start):round(len(ids) * end)]
            y = make_targets(labels, query, len(herbs))
            results, arrays = {}, {}
            for name, values in candidates(*design_data, labels, train, query, len(herbs)):
                results[name] = f1(values, y)
                arrays[name] = values.astype(np.float32)
            validation[str(start)] = results
            print(start, end, sorted(results.items(), key=lambda item: -item[1]), flush=True)
            np.savez(args.output_dir / f'fold_{start:.2f}.npz', ids=query, **arrays)
    (args.output_dir / 'validation.json').write_text(json.dumps(validation, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

