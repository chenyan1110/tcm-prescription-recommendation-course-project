"""Measure checkpoint averaging on separate contiguous validation blocks."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from advanced_solution import normalize_rows
from ensemble_experiment import hybrid_scores, neural_scores, prevalence_logit
from neural_experiment import DirectRecommender, asymmetric_loss, make_targets
from v5_evaluate import ROOT, f1, f1_rows, make_dataset

FOLDS = ((0.55, 0.70), (0.70, 0.85), (0.85, 1.0), (0.80, 1.0))
MIX = (0.20, 0.40)


def train_snapshots(design, labels, train, query, items):
    groups, onehot, semantic, _ = design
    x = np.concatenate((onehot, semantic), axis=1)
    target = make_targets(labels, train, items)
    n = np.bincount(groups[train], minlength=len(x))
    sums = np.zeros((len(x), items), dtype=np.float32)
    np.add.at(sums, groups[train], target)
    y = torch.from_numpy(sums / np.maximum(n[:, None], 1).astype(np.float32))
    x = torch.from_numpy(x)
    q, inverse = np.unique(groups[query], return_inverse=True)
    train_group = groups[train]
    scores = []
    for seed in (2718, 3141):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = DirectRecommender(x.shape[1], items, 256, 0.15, target.mean(axis=0))
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
        snapshots = []
        for epoch in range(1, 13):
            model.train()
            for idx in np.array_split(rng.permutation(train_group), 28):
                opt.zero_grad(set_to_none=True)
                loss = asymmetric_loss(model(x[idx]), y[idx], gamma_neg=4.0, clip=0.05)
                loss.backward()
                opt.step()
            if epoch >= 5:
                model.eval()
                with torch.no_grad():
                    snapshots.append(normalize_rows(model(x[q]).numpy()))
        scores.append(snapshots)
    early = np.mean([v[:4] for v in scores], axis=(0, 1))[inverse]
    late = np.mean([v[4:] for v in scores], axis=(0, 1))[inverse]
    first = scores[0][3][inverse]
    return {'single_epoch8': first, 'average_early': early,
            'average_all': (early + late) * 0.5}


def v3_validation(design, labels, train, query, items):
    groups, onehot, semantic, _ = design
    x = torch.from_numpy(np.concatenate((onehot, semantic), axis=1)[groups[query]])
    def direct(folder):
        return normalize_rows(neural_scores(ROOT / folder / 'best_model.pt', x, items))
    d = direct('neural_validation_asl_domain')
    m = direct('neural_validation_asl_metric')
    b = direct('neural_validation_bce')
    hv = np.load(ROOT / 'features' / 'herb_bge.npz', allow_pickle=False)['vectors'].astype(np.float32)
    hv /= np.maximum(np.linalg.norm(hv, axis=1, keepdims=True), 1e-8)
    h = normalize_rows(hybrid_scores(ROOT / 'hybrid_validation_domain/best_model.pt', x, hv))
    trend = prevalence_logit(labels, train[-2000:], items) - prevalence_logit(labels, train, items)
    trend = (trend - trend.mean()) / max(trend.std(), 1e-8)
    return 0.725 * (0.8 * d + 0.1 * m + 0.1 * b) + 0.275 * h - 0.06 * trend[None, :]


def block_interval(delta):
    rng = np.random.default_rng(9876)
    means = []
    block_count = int(np.ceil(len(delta) / 64))
    for _ in range(2000):
        start = rng.integers(0, len(delta), size=block_count)
        indices = (start[:, None] + np.arange(64)) % len(delta)
        means.append(delta[indices].mean())
    return [float(v) for v in np.quantile(means, [0.025, 0.975])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=float, nargs='+', default=[start for start, _ in FOLDS])
    parser.add_argument('--diagnostics', type=Path, default=ROOT / 'v5_stability_diagnostics')
    args = parser.parse_args()
    torch.set_num_threads(2)
    labels, _, herbs, design = make_dataset()
    ids = np.asarray(sorted(labels))
    with threadpool_limits(limits=2):
        args.diagnostics.mkdir(exist_ok=True)
        for start, end in FOLDS:
            if start not in args.start:
                continue
            train = ids[:round(len(ids) * start)]
            query = ids[round(len(ids) * start):round(len(ids) * end)]
            target = make_targets(labels, query, len(herbs))
            models = train_snapshots(design, labels, train, query, len(herbs))
            results = {name: f1(scores, target) for name, scores in models.items()}
            if start == 0.80:
                base = v3_validation(design, labels, train, query, len(herbs))
                baseline = f1_rows(base, target)
                results['v3'] = float(baseline.mean())
                for name in ('average_early', 'average_all'):
                    for weight in MIX:
                        gain = f1_rows((1 - weight) * base + weight * models[name], target) - baseline
                        results[f'{name}_{weight:g}'] = {'gain': float(gain.mean()),
                                                         'ci95_blocks64': block_interval(gain)}
                models['v3'] = base
            print(start, end, results, flush=True)
            np.savez(args.diagnostics / f'fold_{start:.2f}.npz', ids=query, **models)
            (args.diagnostics / f'fold_{start:.2f}.json').write_text(
                json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

