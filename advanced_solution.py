"""
优化版中药处方推荐。

训练三个互补的直接多标签模型：
1. 使用无标签测试症状分布做领域重加权的 ASL 模型；
2. 按处方长度对正标签加权的 ASL 模型；
3. 普通 BCE 模型。

最终对三个模型的逐记录标准化分数融合。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression

from data import load_data, write_submission
from neural_experiment import DirectRecommender, asymmetric_loss, make_features, make_targets
from solution import validate_submission


ROOT = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def normalize_rows(scores):
    return (scores - scores.mean(axis=1, keepdims=True)) / np.maximum(
        scores.std(axis=1, keepdims=True), 1e-8)


def domain_weights(x_train, x_test, num_symptoms, seed):
    domain_x = np.concatenate((x_train[:, :num_symptoms], x_test[:, :num_symptoms]), axis=0)
    domain_y = np.concatenate((np.zeros(len(x_train), dtype=np.int64),
                               np.ones(len(x_test), dtype=np.int64)))
    classifier = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
    classifier.fit(domain_x, domain_y)
    probability = classifier.predict_proba(domain_x[:len(x_train)])[:, 1]
    ratio = probability / np.maximum(1 - probability, 1e-6) * len(x_train) / len(x_test)
    ratio = np.clip(ratio, 0.25, 4.0)
    ratio /= ratio.mean()
    return ratio.astype(np.float32)


@torch.inference_mode()
def score(model, x, batch_size):
    model.eval()
    values = []
    for start in range(0, len(x), batch_size):
        values.append(model(x[start:start + batch_size]).cpu().numpy())
    return np.concatenate(values, axis=0)


def train_model(name, x_train, y_train, x_test, prevalence, output_dir, *, seed, epochs,
                loss_name, batch_size, threads, train_weight=None, positive_weight=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    model = DirectRecommender(x_train.shape[1], y_train.shape[1], 256, 0.1, prevalence)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    train_weight = torch.ones(len(x_train)) if train_weight is None else torch.from_numpy(train_weight)
    positive_weight = torch.ones(len(x_train)) if positive_weight is None else torch.from_numpy(positive_weight)
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(x_train))
        total = 0.0
        for start in range(0, len(order), batch_size):
            idx = torch.as_tensor(order[start:start + batch_size], dtype=torch.long)
            logits = model(x_train[idx])
            target = y_train[idx]
            if loss_name == 'bce':
                loss = F.binary_cross_entropy_with_logits(logits, target)
            else:
                loss = asymmetric_loss(logits, target, gamma_neg=4.0, clip=0.05,
                                       sample_weight=train_weight[idx],
                                       positive_weight=positive_weight[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        record = {'epoch': epoch, 'loss': total / len(x_train)}
        history.append(record)
        print(f'{name} {json.dumps(record)}', flush=True)

    torch.save({'name': name, 'state_dict': model.state_dict(), 'seed': seed, 'epochs': epochs,
                'loss': loss_name, 'input_dim': x_train.shape[1], 'hidden': 256, 'dropout': 0.1},
               output_dir / f'{name}.pt')
    (output_dir / f'{name}_history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    return score(model, x_test, batch_size)


def predictions_from_scores(scores, user_ids):
    ranked = np.argsort(-scores, axis=1, kind='stable')[:, :5]
    return {uid: row.tolist() for uid, row in zip(user_ids, ranked)}


def prevalence_logit(labels, user_ids, num_items, smoothing=5.0):
    counts = np.zeros(num_items, dtype=np.float64)
    for uid in user_ids:
        counts[list(labels[uid])] += 1
    probability = (counts + smoothing) / (len(user_ids) + 2 * smoothing)
    return np.log(probability) - np.log1p(-probability)


def run(args):
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError('输出目录非空，请更换 --output-dir')
    args.output_dir.mkdir(parents=True, exist_ok=True)

    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    train_ids = sorted(labels)
    test_ids = sorted(test)
    symptom_vectors = np.load(args.features_dir / 'symptom_bge.npz', allow_pickle=False)['vectors'].astype(np.float32)
    x_train_np = make_features(features, train_ids, symptom_vectors, len(symptoms))
    x_test_np = make_features(test, test_ids, symptom_vectors, len(symptoms))
    x_train = torch.from_numpy(x_train_np)
    x_test = torch.from_numpy(x_test_np)
    y_train = torch.from_numpy(make_targets(labels, train_ids, len(herbs)))
    prevalence = y_train.mean(dim=0).numpy()

    domain = domain_weights(x_train_np, x_test_np, len(symptoms), args.seed)
    metric = np.asarray([(2.0 / (5 + len(labels[uid]))) ** 1.0 for uid in train_ids],
                        dtype=np.float32)
    metric /= metric.mean()
    print(f'domain_weight min={domain.min():.3f} mean={domain.mean():.3f} max={domain.max():.3f}', flush=True)
    print(f'metric_weight min={metric.min():.3f} mean={metric.mean():.3f} max={metric.max():.3f}', flush=True)

    domain_score = train_model(
        'domain_asl', x_train, y_train, x_test, prevalence, args.output_dir,
        seed=args.seed, epochs=args.domain_epochs, loss_name='asl', batch_size=args.batch_size,
        threads=args.threads, train_weight=domain)
    metric_score = train_model(
        'metric_asl', x_train, y_train, x_test, prevalence, args.output_dir,
        seed=args.seed, epochs=args.metric_epochs, loss_name='asl', batch_size=args.batch_size,
        threads=args.threads, positive_weight=metric)
    bce_score = train_model(
        'bce', x_train, y_train, x_test, prevalence, args.output_dir,
        seed=2026, epochs=args.bce_epochs, loss_name='bce', batch_size=args.batch_size,
        threads=args.threads)

    domain_z = normalize_rows(domain_score)
    metric_z = normalize_rows(metric_score)
    bce_z = normalize_rows(bce_score)
    ensemble = 0.8 * domain_z + 0.1 * metric_z + 0.1 * bce_z

    submission = args.output_dir / 'submission_advanced.csv'
    write_submission(submission, predictions_from_scores(ensemble, test_ids))
    validate_submission(submission, test, len(herbs))

    # 独立备选：如平台分数显示隐藏集的分布偏移更强，可比较该文件。
    recent = train_ids[-2000:]
    trend = prevalence_logit(labels, recent, len(herbs)) - prevalence_logit(labels, train_ids, len(herbs))
    trend = (trend - trend.mean()) / max(trend.std(), 1e-8)
    trend_scores = ensemble - 0.1 * trend[None, :]
    trend_submission = args.output_dir / 'submission_advanced_trend.csv'
    write_submission(trend_submission, predictions_from_scores(trend_scores, test_ids))
    validate_submission(trend_submission, test, len(herbs))

    domain_submission = args.output_dir / 'submission_domain_only.csv'
    write_submission(domain_submission, predictions_from_scores(domain_z, test_ids))
    validate_submission(domain_submission, test, len(herbs))

    np.savez_compressed(args.output_dir / 'test_scores.npz', user_ids=np.asarray(test_ids),
                        domain=domain_score.astype(np.float32), metric=metric_score.astype(np.float32),
                        bce=bce_score.astype(np.float32), ensemble=ensemble.astype(np.float32))
    metadata = {
        'recommended_submission': submission.name,
        'alternative_submissions': [trend_submission.name, domain_submission.name],
        'ensemble_weights': {'domain_asl': 0.8, 'metric_asl': 0.1, 'bce': 0.1},
        'epochs': {'domain_asl': args.domain_epochs, 'metric_asl': args.metric_epochs,
                   'bce': args.bce_epochs},
        'validation': {
            'split': 'first 80% train IDs vs last 20%',
            'best_single_domain_asl': 0.23566109547023084,
            'selected_ensemble': 0.237684,
            'previous_statistical_model': 0.224872,
        },
        'submission_sha256': {
            submission.name: sha256(submission),
            trend_submission.name: sha256(trend_submission),
            domain_submission.name: sha256(domain_submission),
        },
    }
    (args.output_dir / 'run_metadata.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--features-dir', type=Path, default=ROOT / 'features')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'result_optimized_v2')
    parser.add_argument('--seed', type=int, default=2027)
    parser.add_argument('--domain-epochs', type=int, default=8)
    parser.add_argument('--metric-epochs', type=int, default=14)
    parser.add_argument('--bce-epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--threads', type=int, default=4)
    run(parser.parse_args())
