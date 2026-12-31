"""在同一个顺序留出集上融合统计、ASL和BCE模型。"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from data import load_data
from metrics import f1_at_5
from neural_experiment import DirectRecommender, make_features
from hybrid_experiment import HybridRecommender
from ridge_experiment import design_matrix, feature_map, targets
from solution import fit, load_semantic


ROOT = Path(__file__).resolve().parent


def normalize(scores):
    return (scores - scores.mean(axis=1, keepdims=True)) / np.maximum(
        scores.std(axis=1, keepdims=True), 1e-8)


@torch.inference_mode()
def neural_scores(checkpoint_path, x, num_items, batch_size=512):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model = DirectRecommender(
        checkpoint['input_dim'], num_items, checkpoint['hidden'], checkpoint['dropout'],
        np.full(num_items, 0.5, dtype=np.float32))
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    values = []
    for start in range(0, len(x), batch_size):
        values.append(model(x[start:start + batch_size]).numpy())
    return np.concatenate(values, axis=0)


@torch.inference_mode()
def hybrid_scores(checkpoint_path, x, herb_vectors, batch_size=512):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model = HybridRecommender(checkpoint['input_dim'], torch.from_numpy(herb_vectors),
                              checkpoint['hidden'], checkpoint['semantic_dim'],
                              checkpoint['dropout'], np.full(len(herb_vectors), 0.5, dtype=np.float32))
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    values = []
    for start in range(0, len(x), batch_size):
        values.append(model(x[start:start + batch_size]).numpy())
    return np.concatenate(values, axis=0)


def statistical_scores(features, user_ids, fitted, semantic, smoothing=3.0,
                       pair_weight=0.75, semantic_beta=0.4):
    result = np.zeros((len(user_ids), len(fitted['global_score'])), dtype=np.float64)
    symptom_vectors, herb_vectors = semantic
    for row, uid in enumerate(user_ids):
        key = tuple(sorted(features[uid]))
        singles = []
        for symptom_id in key:
            n = fitted['symptom_n'][symptom_id]
            if n:
                singles.append((fitted['symptom_sum'][symptom_id] + smoothing * fitted['global_score']) /
                               (n + smoothing))
        single = np.mean(singles, axis=0) if singles else fitted['global_score']
        pairs = []
        for pair in combinations(key, 2):
            n = fitted['pair_n'].get(pair, 0)
            if n:
                pairs.append((fitted['pair_sum'][pair] + smoothing * single) / (n + smoothing))
        backoff = (single + pair_weight * np.mean(pairs, axis=0)) / (1 + pair_weight) if pairs else single
        n = fitted['exact_n'].get(key, 0)
        score = (fitted['exact_sum'][key] + smoothing * backoff) / (n + smoothing) if n else backoff
        query = symptom_vectors[np.asarray(key)].mean(axis=0)
        query /= max(np.linalg.norm(query), 1e-12)
        sem = query @ herb_vectors.T
        score = (score - score.mean()) / max(score.std(), 1e-12)
        sem = (sem - sem.mean()) / max(sem.std(), 1e-12)
        result[row] = score + semantic_beta / np.sqrt(1 + n) * sem
    return result


def score_matrix(matrix, user_ids, truth):
    top = np.argsort(-matrix, axis=1, kind='stable')[:, :5]
    predictions = {uid: row.tolist() for uid, row in zip(user_ids, top)}
    return f1_at_5(predictions, truth)


def cooccurrence_transition(labels, train_ids, num_items):
    counts = np.zeros((num_items, num_items), dtype=np.float64)
    item_counts = np.zeros(num_items, dtype=np.float64)
    for uid in train_ids:
        items = np.asarray(sorted(labels[uid]), dtype=np.int64)
        item_counts[items] += 1
        counts[np.ix_(items, items)] += 1
    np.fill_diagonal(counts, 0)
    return counts / np.maximum(item_counts[:, None], 1)


def softmax_rows(scores, temperature):
    values = scores / temperature
    values -= values.max(axis=1, keepdims=True)
    values = np.exp(values)
    return values / values.sum(axis=1, keepdims=True)


def prevalence_logit(labels, user_ids, num_items, smoothing=5.0):
    counts = np.zeros(num_items, dtype=np.float64)
    for uid in user_ids:
        counts[list(labels[uid])] += 1
    probability = (counts + smoothing) / (len(user_ids) + 2 * smoothing)
    return np.log(probability) - np.log1p(-probability)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--asl', type=Path, default=ROOT / 'neural_validation_asl' / 'best_model.pt')
    parser.add_argument('--asl2', type=Path, default=ROOT / 'neural_validation_asl_seed2027' / 'best_model.pt')
    parser.add_argument('--bce', type=Path, default=ROOT / 'neural_validation_bce' / 'best_model.pt')
    parser.add_argument('--domain', type=Path, default=ROOT / 'neural_validation_asl_domain' / 'best_model.pt')
    parser.add_argument('--metric', type=Path, default=ROOT / 'neural_validation_asl_metric' / 'best_model.pt')
    parser.add_argument('--hybrid', type=Path, default=ROOT / 'hybrid_validation_domain' / 'best_model.pt')
    parser.add_argument('--step', type=float, default=0.1)
    args = parser.parse_args()

    features, labels, _, herbs, symptoms = load_data(ROOT / 'data')
    ids = sorted(labels)
    cut = int(round(len(ids) * 0.8))
    train_ids, val_ids = ids[:cut], ids[cut:]
    symptom_vectors = np.load(ROOT / 'features' / 'symptom_bge.npz', allow_pickle=False)['vectors'].astype(np.float32)
    x_val = torch.from_numpy(make_features(features, val_ids, symptom_vectors, len(symptoms)))
    truth = {uid: labels[uid] for uid in val_ids}

    asl = normalize(neural_scores(args.asl, x_val, len(herbs)))
    asl2 = normalize(neural_scores(args.asl2, x_val, len(herbs)))
    bce = normalize(neural_scores(args.bce, x_val, len(herbs)))
    domain = normalize(neural_scores(args.domain, x_val, len(herbs)))
    metric = normalize(neural_scores(args.metric, x_val, len(herbs)))
    herb_vectors = np.load(ROOT / 'features' / 'herb_bge.npz', allow_pickle=False)['vectors'].astype(np.float32)
    herb_vectors /= np.maximum(np.linalg.norm(herb_vectors, axis=1, keepdims=True), 1e-8)
    hybrid = normalize(hybrid_scores(args.hybrid, x_val, herb_vectors))
    fitted = fit(features, labels, train_ids, len(symptoms), len(herbs), metric_power=0.5)
    stats = normalize(statistical_scores(features, val_ids, fitted, load_semantic(ROOT / 'features')))

    print(f'asl={score_matrix(asl, val_ids, truth):.6f}')
    print(f'asl2={score_matrix(asl2, val_ids, truth):.6f}')
    print(f'bce={score_matrix(bce, val_ids, truth):.6f}')
    print(f'domain={score_matrix(domain, val_ids, truth):.6f}')
    print(f'metric={score_matrix(metric, val_ids, truth):.6f}')
    print(f'hybrid={score_matrix(hybrid, val_ids, truth):.6f}')
    print(f'stats={score_matrix(stats, val_ids, truth):.6f}')
    grid = np.arange(0, 1 + args.step / 2, args.step)
    rows = []
    for w_asl in grid:
        for w_bce in grid:
            w_stats = 1 - w_asl - w_bce
            if w_stats < -1e-9:
                continue
            matrix = w_asl * asl + w_bce * bce + max(0, w_stats) * stats
            score = score_matrix(matrix, val_ids, truth)
            rows.append((score, w_asl, w_bce, max(0, w_stats)))
    for row in sorted(rows, reverse=True)[:15]:
        print(f'f1={row[0]:.6f} asl={row[1]:.2f} bce={row[2]:.2f} stats={row[3]:.2f}')

    neural_rows = []
    for w_asl in grid:
        for w_asl2 in grid:
            w_bce = 1 - w_asl - w_asl2
            if w_bce < -1e-9:
                continue
            value = score_matrix(w_asl * asl + w_asl2 * asl2 + max(0, w_bce) * bce,
                                 val_ids, truth)
            neural_rows.append((value, w_asl, w_asl2, max(0, w_bce)))
    print('multi seed neural blend')
    for row in sorted(neural_rows, reverse=True)[:15]:
        print(f'f1={row[0]:.6f} asl2026={row[1]:.2f} asl2027={row[2]:.2f} bce={row[3]:.2f}')

    domain_rows = []
    for w_asl2 in grid:
        for w_domain in grid:
            w_bce = 1 - w_asl2 - w_domain
            if w_bce < -1e-9:
                continue
            value = score_matrix(w_asl2 * asl2 + w_domain * domain + max(0, w_bce) * bce,
                                 val_ids, truth)
            domain_rows.append((value, w_asl2, w_domain, max(0, w_bce)))
    print('domain weighted blend')
    for row in sorted(domain_rows, reverse=True)[:15]:
        print(f'f1={row[0]:.6f} asl2027={row[1]:.2f} domain={row[2]:.2f} bce={row[3]:.2f}')

    metric_rows = []
    for w_asl2 in grid:
        for w_domain in grid:
            for w_metric in grid:
                w_bce = 1 - w_asl2 - w_domain - w_metric
                if w_bce < -1e-9:
                    continue
                value = score_matrix(w_asl2 * asl2 + w_domain * domain + w_metric * metric +
                                     max(0, w_bce) * bce, val_ids, truth)
                metric_rows.append((value, w_asl2, w_domain, w_metric, max(0, w_bce)))
    print('metric aligned blend')
    for row in sorted(metric_rows, reverse=True)[:15]:
        print(f'f1={row[0]:.6f} asl2027={row[1]:.2f} domain={row[2]:.2f} '
              f'metric={row[3]:.2f} bce={row[4]:.2f}')

    base = 0.2 * asl2 + 0.5 * domain + 0.2 * metric + 0.1 * bce
    print('hybrid semantic blend')
    for weight in np.arange(0.05, 0.51, 0.05):
        value = score_matrix((1 - weight) * base + weight * hybrid, val_ids, truth)
        print(f'f1={value:.6f} hybrid_weight={weight:.2f}')

    # 与正式 v2 提交完全一致的三模型权重，避免验证最优组合与平台基线不一致。
    v2_base = 0.8 * domain + 0.1 * metric + 0.1 * bce
    print('v2 platform base + hybrid semantic blend')
    print(f'f1={score_matrix(v2_base, val_ids, truth):.6f} hybrid_weight=0.00')
    for weight in np.arange(0.05, 0.55, 0.05):
        value = score_matrix((1 - weight) * v2_base + weight * hybrid, val_ids, truth)
        print(f'f1={value:.6f} hybrid_weight={weight:.2f}')
    global_logit = prevalence_logit(labels, train_ids, len(herbs))
    popularity = (global_logit - global_logit.mean()) / max(global_logit.std(), 1e-8)
    print('global popularity adjustment')
    for weight in (-0.5, -0.3, -0.2, -0.15, -0.1, -0.05, 0.05, 0.1, 0.2):
        value = score_matrix(base + weight * popularity[None, :], val_ids, truth)
        print(f'f1={value:.6f} popularity_weight={weight:.2f}')
    print('temporal prevalence adjustment')
    joint_rows = []
    for window in (2000, 5000, 10000, 15000):
        recent_logit = prevalence_logit(labels, train_ids[-window:], len(herbs))
        delta = recent_logit - global_logit
        delta = (delta - delta.mean()) / max(delta.std(), 1e-8)
        for weight in (-0.3, -0.2, -0.1, 0.1, 0.2, 0.3):
            value = score_matrix(base + weight * delta[None, :], val_ids, truth)
            print(f'f1={value:.6f} window={window} weight={weight:.2f}')
        if window == 2000:
            for hybrid_weight in np.arange(0.10, 0.31, 0.025):
                semantic_base = (1 - hybrid_weight) * v2_base + hybrid_weight * hybrid
                for trend_weight in np.arange(-0.12, 0.001, 0.02):
                    value = score_matrix(semantic_base + trend_weight * delta[None, :],
                                         val_ids, truth)
                    joint_rows.append((value, hybrid_weight, trend_weight))
    print('v2 hybrid + temporal joint search')
    for value, hybrid_weight, trend_weight in sorted(joint_rows, reverse=True)[:15]:
        print(f'f1={value:.6f} hybrid_weight={hybrid_weight:.3f} '
              f'trend_weight={trend_weight:.3f}')
    ridge_pairs = feature_map(features, train_ids, 50)
    ridge_train = design_matrix(features, train_ids, len(symptoms), ridge_pairs)
    ridge_val = design_matrix(features, val_ids, len(symptoms), ridge_pairs)
    ridge_target = targets(labels, train_ids, len(herbs), 0.5)
    ridge_alpha = 10.0
    ridge_coef = np.linalg.solve(
        ridge_train.T @ ridge_train + ridge_alpha * np.eye(ridge_train.shape[1]),
        ridge_train.T @ ridge_target)
    ridge = normalize(ridge_val @ ridge_coef)
    print(f'ridge={score_matrix(ridge, val_ids, truth):.6f}')
    print('neural ridge blend')
    for weight in np.arange(0, 0.51, 0.05):
        value = score_matrix((1 - weight) * base + weight * ridge, val_ids, truth)
        print(f'f1={value:.6f} ridge_weight={weight:.2f}')

    transition = cooccurrence_transition(labels, train_ids, len(herbs))
    graph_rows = []
    for temperature in (0.25, 0.5, 1.0, 2.0):
        propagated = normalize(softmax_rows(base, temperature) @ transition)
        for weight in np.arange(0.05, 1.01, 0.05):
            score = score_matrix(base + weight * propagated, val_ids, truth)
            graph_rows.append((score, temperature, weight))
    print('graph propagation')
    for score, temperature, weight in sorted(graph_rows, reverse=True)[:15]:
        print(f'f1={score:.6f} temperature={temperature:.2f} weight={weight:.2f}')


if __name__ == '__main__':
    main()
