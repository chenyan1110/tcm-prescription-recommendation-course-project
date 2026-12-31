"""第三版：在已获平台验证的 v2 集成上加入中药语义共享头与轻量趋势校正。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from advanced_solution import domain_weights, normalize_rows, prevalence_logit
from data import load_data, write_submission
from hybrid_experiment import HybridRecommender
from neural_experiment import asymmetric_loss, make_features, make_targets
from solution import validate_submission


ROOT = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


@torch.inference_mode()
def score(model, x, batch_size):
    model.eval()
    chunks = []
    for start in range(0, len(x), batch_size):
        chunks.append(model(x[start:start + batch_size]).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def predictions(scores, user_ids):
    top = np.argsort(-scores, axis=1, kind='stable')[:, :5]
    return {uid: row.tolist() for uid, row in zip(user_ids, top)}


def disagreement(left, right):
    left_top = np.argsort(-left, axis=1, kind='stable')[:, :5]
    right_top = np.argsort(-right, axis=1, kind='stable')[:, :5]
    overlap = np.asarray([len(set(a) & set(b)) for a, b in zip(left_top, right_top)])
    return {
        'changed_rows': int(np.sum(overlap < 5)),
        'changed_row_rate': float(np.mean(overlap < 5)),
        'mean_top5_overlap': float(overlap.mean()),
    }


def train_hybrid(x_train, y_train, x_test, herb_vectors, prevalence, sample_weight,
                 *, seed, epochs, batch_size, threads, output_dir):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    model = HybridRecommender(
        x_train.shape[1], torch.from_numpy(herb_vectors), hidden=256,
        semantic_dim=128, dropout=0.1, prevalence=prevalence)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    weights = torch.from_numpy(sample_weight)
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(x_train))
        total = 0.0
        for start in range(0, len(order), batch_size):
            idx = torch.as_tensor(order[start:start + batch_size], dtype=torch.long)
            logits = model(x_train[idx])
            loss = asymmetric_loss(logits, y_train[idx], gamma_neg=4.0, clip=0.05,
                                   sample_weight=weights[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        record = {
            'epoch': epoch,
            'loss': total / len(x_train),
            'semantic_scale': model.semantic_scale.exp().item(),
        }
        history.append(record)
        print(json.dumps(record), flush=True)

    torch.save({
        'state_dict': model.state_dict(), 'seed': seed, 'epochs': epochs,
        'input_dim': x_train.shape[1], 'hidden': 256, 'semantic_dim': 128,
        'dropout': 0.1,
    }, output_dir / 'hybrid_domain_asl.pt')
    (output_dir / 'hybrid_history.json').write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding='utf-8')
    return score(model, x_test, batch_size), history


def run(args):
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError('输出目录非空，请更换 --output-dir')
    args.output_dir.mkdir(parents=True, exist_ok=True)

    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    train_ids, test_ids = sorted(labels), sorted(test)
    symptom_vectors = np.load(
        args.features_dir / 'symptom_bge.npz', allow_pickle=False)['vectors'].astype(np.float32)
    herb_vectors = np.load(
        args.features_dir / 'herb_bge.npz', allow_pickle=False)['vectors'].astype(np.float32)
    herb_vectors /= np.maximum(np.linalg.norm(herb_vectors, axis=1, keepdims=True), 1e-8)
    x_train_np = make_features(features, train_ids, symptom_vectors, len(symptoms))
    x_test_np = make_features(test, test_ids, symptom_vectors, len(symptoms))
    x_train, x_test = torch.from_numpy(x_train_np), torch.from_numpy(x_test_np)
    y_train = torch.from_numpy(make_targets(labels, train_ids, len(herbs)))
    prevalence = y_train.mean(dim=0).numpy()
    weights = domain_weights(x_train_np, x_test_np, len(symptoms), args.seed)
    print(f'domain_weight min={weights.min():.3f} mean={weights.mean():.3f} '
          f'max={weights.max():.3f}', flush=True)

    hybrid_raw, history = train_hybrid(
        x_train, y_train, x_test, herb_vectors, prevalence, weights,
        seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
        threads=args.threads, output_dir=args.output_dir)
    hybrid = normalize_rows(hybrid_raw)

    with np.load(args.v2_scores, allow_pickle=False) as old:
        old_ids = old['user_ids'].astype(np.int64)
        if old_ids.tolist() != test_ids:
            raise ValueError('v2 分数中的测试 user_id 与当前数据不一致')
        v2 = (0.8 * normalize_rows(old['domain']) +
              0.1 * normalize_rows(old['metric']) +
              0.1 * normalize_rows(old['bce']))

    global_logit = prevalence_logit(labels, train_ids, len(herbs))
    recent_logit = prevalence_logit(labels, train_ids[-2000:], len(herbs))
    trend = recent_logit - global_logit
    trend = (trend - trend.mean()) / max(trend.std(), 1e-8)

    semantic = 0.8 * v2 + 0.2 * hybrid
    joint = 0.725 * v2 + 0.275 * hybrid - 0.06 * trend[None, :]
    conservative = 0.85 * v2 + 0.15 * hybrid - 0.02 * trend[None, :]
    variants = {
        'submission_v3_joint.csv': joint,
        'submission_v3_semantic.csv': semantic,
        'submission_v3_conservative.csv': conservative,
    }
    hashes = {}
    comparisons = {}
    unique_herbs = {}
    for name, values in variants.items():
        path = args.output_dir / name
        write_submission(path, predictions(values, test_ids))
        validate_submission(path, test, len(herbs))
        hashes[name] = sha256(path)
        comparisons[name] = disagreement(v2, values)
        unique_herbs[name] = int(len(np.unique(np.argsort(-values, axis=1)[:, :5])))

    np.savez_compressed(
        args.output_dir / 'test_scores_v3.npz', user_ids=np.asarray(test_ids),
        v2=v2.astype(np.float32), hybrid=hybrid_raw.astype(np.float32),
        semantic=semantic.astype(np.float32), joint=joint.astype(np.float32),
        conservative=conservative.astype(np.float32), trend=trend.astype(np.float32))
    metadata = {
        'recommended_submission': 'submission_v3_joint.csv',
        'submission_order': [
            'submission_v3_joint.csv', 'submission_v3_conservative.csv',
            'submission_v3_semantic.csv'],
        'full_train_epochs': args.epochs,
        'validation': {
            'split': 'first 80% train IDs vs last 20%',
            'v2_platform_aligned_base': 0.237684,
            'semantic_only_best': 0.238198,
            'joint_best': 0.239167,
            'temporal_feature_model_rejected': 0.228377,
        },
        'weights': {
            'joint': {'v2': 0.725, 'hybrid': 0.275, 'trend': -0.06},
            'semantic': {'v2': 0.8, 'hybrid': 0.2, 'trend': 0.0},
            'conservative': {'v2': 0.85, 'hybrid': 0.15, 'trend': -0.02},
        },
        'difference_from_v2': comparisons,
        'unique_recommended_herbs': unique_herbs,
        'submission_sha256': hashes,
        'hybrid_final': history[-1],
    }
    (args.output_dir / 'run_metadata.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--features-dir', type=Path, default=ROOT / 'features')
    parser.add_argument('--v2-scores', type=Path,
                        default=ROOT / 'result_optimized_v2' / 'test_scores.npz')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'result_optimized_v3')
    parser.add_argument('--seed', type=int, default=2027)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--threads', type=int, default=4)
    run(parser.parse_args())
