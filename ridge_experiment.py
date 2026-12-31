"""带症状对交互的多输出岭回归实验。"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from data import load_data
from metrics import f1_at_5


ROOT = Path(__file__).resolve().parent


def feature_map(features, train_ids, min_pair_count):
    counts = Counter(pair for uid in train_ids for pair in combinations(sorted(features[uid]), 2))
    selected = sorted(pair for pair, count in counts.items() if count >= min_pair_count)
    return {pair: index for index, pair in enumerate(selected)}


def design_matrix(features, user_ids, num_symptoms, pairs):
    x = np.zeros((len(user_ids), num_symptoms + len(pairs) + 1), dtype=np.float64)
    x[:, -1] = 1.0
    for row, uid in enumerate(user_ids):
        symptoms = sorted(features[uid])
        x[row, symptoms] = 1.0
        for pair in combinations(symptoms, 2):
            index = pairs.get(pair)
            if index is not None:
                x[row, num_symptoms + index] = 1.0
    return x


def targets(labels, user_ids, num_items, metric_power):
    y = np.zeros((len(user_ids), num_items), dtype=np.float64)
    for row, uid in enumerate(user_ids):
        weight = (2.0 / (5 + len(labels[uid]))) ** metric_power
        y[row, list(labels[uid])] = weight
    return y


def evaluate(scores, user_ids, truth):
    top = np.argsort(-scores, axis=1, kind='stable')[:, :5]
    return f1_at_5({uid: row.tolist() for uid, row in zip(user_ids, top)}, truth)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--min-pair-count', type=int, default=10)
    parser.add_argument('--metric-power', type=float, default=0.5)
    parser.add_argument('--alpha', type=float, nargs='+', default=[0.01, 0.1, 1, 10, 100, 1000])
    args = parser.parse_args()

    features, labels, _, herbs, symptoms = load_data(ROOT / 'data')
    ids = sorted(labels)
    cut = int(round(len(ids) * 0.8))
    train_ids, val_ids = ids[:cut], ids[cut:]
    pairs = feature_map(features, train_ids, args.min_pair_count)
    x_train = design_matrix(features, train_ids, len(symptoms), pairs)
    x_val = design_matrix(features, val_ids, len(symptoms), pairs)
    y_train = targets(labels, train_ids, len(herbs), args.metric_power)
    truth = {uid: labels[uid] for uid in val_ids}
    print(f'features={x_train.shape[1]} pairs={len(pairs)}', flush=True)

    gram = x_train.T @ x_train
    cross = x_train.T @ y_train
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    projected = eigenvectors.T @ cross
    for alpha in args.alpha:
        coefficients = eigenvectors @ (projected / (eigenvalues[:, None] + alpha))
        score = evaluate(x_val @ coefficients, val_ids, truth)
        print(f'alpha={alpha:g} f1@5={score:.6f}', flush=True)


if __name__ == '__main__':
    main()
