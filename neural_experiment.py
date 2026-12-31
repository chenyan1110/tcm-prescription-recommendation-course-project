"""直接多标签神经网络的本地留出实验。"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import load_data
from metrics import f1_at_5


ROOT = Path(__file__).resolve().parent


def make_pair_map(feature_dict, user_ids, min_count):
    if min_count <= 0:
        return {}
    counts = Counter(pair for uid in user_ids for pair in combinations(sorted(feature_dict[uid]), 2))
    selected = sorted(pair for pair, count in counts.items() if count >= min_count)
    return {pair: index for index, pair in enumerate(selected)}


def make_features(feature_dict, user_ids, symptom_vectors, num_symptoms, pair_map=None):
    pair_map = pair_map or {}
    one_hot = np.zeros((len(user_ids), num_symptoms), dtype=np.float32)
    pair_features = np.zeros((len(user_ids), len(pair_map)), dtype=np.float32)
    semantic = np.zeros((len(user_ids), symptom_vectors.shape[1]), dtype=np.float32)
    for row, uid in enumerate(user_ids):
        ids = feature_dict[uid]
        one_hot[row, ids] = 1.0
        for pair in combinations(sorted(ids), 2):
            index = pair_map.get(pair)
            if index is not None:
                pair_features[row, index] = 1.0
        semantic[row] = symptom_vectors[ids].mean(axis=0)
    semantic /= np.maximum(np.linalg.norm(semantic, axis=1, keepdims=True), 1e-8)
    return np.concatenate((one_hot, pair_features, semantic), axis=1)


def make_targets(labels, user_ids, num_items):
    target = np.zeros((len(user_ids), num_items), dtype=np.float32)
    for row, uid in enumerate(user_ids):
        target[row, list(labels[uid])] = 1.0
    return target


def append_temporal_features(x, user_ids, max_uid):
    t = np.asarray(user_ids, dtype=np.float32)[:, None] / max(float(max_uid), 1.0)
    values = [t, t * t]
    for frequency in (1, 2, 4, 8):
        values.append(np.sin(2 * np.pi * frequency * t))
        values.append(np.cos(2 * np.pi * frequency * t))
    return np.concatenate((x, *values), axis=1)


class DirectRecommender(nn.Module):
    def __init__(self, input_dim, num_items, hidden, dropout, prevalence):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_items),
        )
        with torch.no_grad():
            bias = torch.logit(torch.as_tensor(prevalence).clamp(1e-4, 1 - 1e-4))
            self.network[-1].bias.copy_(bias)

    def forward(self, x):
        return self.network(x)


def asymmetric_loss(logits, target, gamma_neg=4.0, clip=0.05, sample_weight=None,
                    positive_weight=None):
    probability = torch.sigmoid(logits)
    positive = target * F.logsigmoid(logits)
    if positive_weight is not None:
        positive = positive * positive_weight[:, None]
    negative_probability = (probability - clip).clamp(min=0, max=1 - 1e-6)
    negative = (1 - target) * torch.log1p(-negative_probability)
    if gamma_neg:
        negative = negative * probability.pow(gamma_neg)
    per_sample = -(positive + negative).mean(dim=1)
    if sample_weight is not None:
        return (per_sample * sample_weight).sum() / sample_weight.sum()
    return per_sample.mean()


def softmax_loss(logits, target):
    distribution = target / target.sum(dim=1, keepdim=True)
    return -(distribution * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


@torch.inference_mode()
def predict(model, x, user_ids, batch_size, device):
    model.eval()
    result = {}
    for start in range(0, len(user_ids), batch_size):
        scores = model(x[start:start + batch_size].to(device)).cpu().numpy()
        ranked = np.argsort(-scores, axis=1, kind='stable')[:, :5]
        result.update({uid: row.tolist() for uid, row in zip(user_ids[start:start + batch_size], ranked)})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--features-dir', type=Path, default=ROOT / 'features')
    parser.add_argument('--split', choices=['sequential', 'random'], default='sequential')
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--loss', choices=['bce', 'asl', 'softmax'], default='asl')
    parser.add_argument('--gamma-neg', type=float, default=4.0)
    parser.add_argument('--clip', type=float, default=0.05)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--pair-min-count', type=int, default=0)
    parser.add_argument('--domain-weight', action='store_true')
    parser.add_argument('--domain-weight-min', type=float, default=0.25)
    parser.add_argument('--domain-weight-max', type=float, default=4.0)
    parser.add_argument('--metric-positive-power', type=float, default=0.0)
    parser.add_argument('--temporal-features', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'neural_validation')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device('cpu')

    features, labels, _, herbs, symptoms = load_data(args.data_dir)
    ids = np.array(sorted(labels), dtype=np.int64)
    if args.split == 'random':
        np.random.default_rng(args.seed).shuffle(ids)
    cut = int(round(len(ids) * (1 - args.val_ratio)))
    train_ids = sorted(ids[:cut].tolist())
    val_ids = sorted(ids[cut:].tolist())

    symptom_vectors = np.load(args.features_dir / 'symptom_bge.npz', allow_pickle=False)['vectors'].astype(np.float32)
    pair_map = make_pair_map(features, train_ids, args.pair_min_count)
    print(f'pair_features={len(pair_map)}', flush=True)
    x_train_np = make_features(features, train_ids, symptom_vectors, len(symptoms), pair_map)
    x_val_np = make_features(features, val_ids, symptom_vectors, len(symptoms), pair_map)
    if args.temporal_features:
        max_uid = max(train_ids + val_ids)
        x_train_np = append_temporal_features(x_train_np, train_ids, max_uid)
        x_val_np = append_temporal_features(x_val_np, val_ids, max_uid)
    x_train = torch.from_numpy(x_train_np)
    x_val = torch.from_numpy(x_val_np)
    y_train = torch.from_numpy(make_targets(labels, train_ids, len(herbs)))
    train_weight = torch.ones(len(train_ids), dtype=torch.float32)
    positive_weight = torch.ones(len(train_ids), dtype=torch.float32)
    if args.metric_positive_power:
        values = np.asarray([(2.0 / (5 + len(labels[uid]))) ** args.metric_positive_power
                             for uid in train_ids], dtype=np.float32)
        values /= values.mean()
        positive_weight = torch.from_numpy(values)
        print(f'positive_weight min={values.min():.3f} mean={values.mean():.3f} max={values.max():.3f}', flush=True)
    if args.domain_weight:
        from sklearn.linear_model import LogisticRegression
        domain_x = np.concatenate((x_train[:, :len(symptoms)].numpy(),
                                   x_val[:, :len(symptoms)].numpy()), axis=0)
        domain_y = np.concatenate((np.zeros(len(train_ids), dtype=np.int64),
                                   np.ones(len(val_ids), dtype=np.int64)))
        classifier = LogisticRegression(C=1.0, max_iter=500, random_state=args.seed)
        classifier.fit(domain_x, domain_y)
        probability = classifier.predict_proba(domain_x[:len(train_ids)])[:, 1]
        ratio = probability / np.maximum(1 - probability, 1e-6) * len(train_ids) / len(val_ids)
        ratio = np.clip(ratio, args.domain_weight_min, args.domain_weight_max)
        ratio /= ratio.mean()
        train_weight = torch.from_numpy(ratio.astype(np.float32))
        print(f'domain_weight min={ratio.min():.3f} mean={ratio.mean():.3f} max={ratio.max():.3f}', flush=True)
    prevalence = y_train.mean(dim=0).numpy()

    model = DirectRecommender(x_train.shape[1], len(herbs), args.hidden, args.dropout, prevalence).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed)
    truth = {uid: labels[uid] for uid in val_ids}
    best_score = -1.0
    best_epoch = 0
    best_state = None
    history = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_ids))
        total_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            idx = torch.as_tensor(order[start:start + args.batch_size], dtype=torch.long)
            xb = x_train[idx].to(device)
            yb = y_train[idx].to(device)
            wb = train_weight[idx].to(device)
            pb = positive_weight[idx].to(device)
            logits = model(xb)
            if args.loss == 'bce':
                loss = F.binary_cross_entropy_with_logits(logits, yb)
            elif args.loss == 'softmax':
                loss = softmax_loss(logits, yb)
            else:
                loss = asymmetric_loss(logits, yb, args.gamma_neg, args.clip, wb, pb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)

        predictions = predict(model, x_val, val_ids, args.batch_size, device)
        score = f1_at_5(predictions, truth)
        record = {'epoch': epoch, 'loss': total_loss / len(train_ids), 'f1_at_5': score}
        history.append(record)
        print(json.dumps(record), flush=True)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        elif epoch - best_epoch >= args.patience:
            break

    torch.save({'state_dict': best_state, 'input_dim': x_train.shape[1], 'hidden': args.hidden,
                'dropout': args.dropout, 'best_epoch': best_epoch, 'best_f1_at_5': best_score,
                'pair_map': pair_map, 'args': vars(args)}, args.output_dir / 'best_model.pt')
    (args.output_dir / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    print(f'best_epoch={best_epoch} best_f1@5={best_score:.6f}', flush=True)


if __name__ == '__main__':
    main()
