"""中药处方 Top-5 推荐的可复现最终方案。

模型使用症状组合、症状对和单症状的层次统计，再用随包提供的 BGE
名称向量为稀有症状组合做轻量语义回退。整个流程无随机性，无需联网。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from data import load_data, write_submission


ROOT = Path(__file__).resolve().parent


def signature(symptoms: list[int]) -> tuple[int, ...]:
    return tuple(sorted(symptoms))


def fit(features, labels, train_ids, num_symptoms, num_items, metric_power):
    global_sum = np.zeros(num_items, dtype=np.float64)
    symptom_sum = np.zeros((num_symptoms, num_items), dtype=np.float64)
    symptom_n = np.zeros(num_symptoms, dtype=np.int64)
    pair_sum = defaultdict(lambda: np.zeros(num_items, dtype=np.float64))
    pair_n = defaultdict(int)
    exact_sum = defaultdict(lambda: np.zeros(num_items, dtype=np.float64))
    exact_n = defaultdict(int)

    for uid in train_ids:
        herb_ids = np.fromiter(labels[uid], dtype=np.int64)
        # 介于普通命中频次与 F1 边际贡献之间，降低超长处方的影响。
        weight = (2.0 / (5 + len(herb_ids))) ** metric_power
        key = signature(features[uid])

        global_sum[herb_ids] += weight
        exact_sum[key][herb_ids] += weight
        exact_n[key] += 1
        for symptom_id in key:
            symptom_sum[symptom_id, herb_ids] += weight
            symptom_n[symptom_id] += 1
        for pair in combinations(key, 2):
            pair_sum[pair][herb_ids] += weight
            pair_n[pair] += 1

    return {
        'global_score': global_sum / len(train_ids),
        'symptom_sum': symptom_sum,
        'symptom_n': symptom_n,
        'pair_sum': pair_sum,
        'pair_n': pair_n,
        'exact_sum': exact_sum,
        'exact_n': exact_n,
    }


def recommend_one(symptoms, fitted, semantic, smoothing, pair_weight, semantic_beta):
    key = signature(symptoms)
    global_score = fitted['global_score']

    single_scores = []
    for symptom_id in key:
        n = fitted['symptom_n'][symptom_id]
        if n:
            single_scores.append(
                (fitted['symptom_sum'][symptom_id] + smoothing * global_score) / (n + smoothing)
            )
    single_backoff = np.mean(single_scores, axis=0) if single_scores else global_score

    pair_scores = []
    for pair in combinations(key, 2):
        n = fitted['pair_n'].get(pair, 0)
        if n:
            pair_scores.append((fitted['pair_sum'][pair] + smoothing * single_backoff) / (n + smoothing))
    if pair_scores:
        pair_backoff = np.mean(pair_scores, axis=0)
        backoff = (single_backoff + pair_weight * pair_backoff) / (1 + pair_weight)
    else:
        backoff = single_backoff

    n_exact = fitted['exact_n'].get(key, 0)
    if n_exact:
        score = (fitted['exact_sum'][key] + smoothing * backoff) / (n_exact + smoothing)
    else:
        score = backoff

    # BGE 只做小幅度校正，并随完全匹配样本数增加而衰减。
    symptom_vectors, herb_vectors = semantic
    query = symptom_vectors[np.asarray(key)].mean(axis=0)
    query /= max(np.linalg.norm(query), 1e-12)
    semantic_score = query @ herb_vectors.T
    score = (score - score.mean()) / max(score.std(), 1e-12)
    semantic_score = (semantic_score - semantic_score.mean()) / max(semantic_score.std(), 1e-12)
    score += semantic_beta / np.sqrt(1 + n_exact) * semantic_score

    candidate = np.argpartition(-score, 4)[:5]
    return candidate[np.lexsort((candidate, -score[candidate]))].tolist(), n_exact


def load_semantic(features_dir):
    symptom_vectors = np.load(features_dir / 'symptom_bge.npz', allow_pickle=False)['vectors'].astype(np.float64)
    herb_vectors = np.load(features_dir / 'herb_bge.npz', allow_pickle=False)['vectors'].astype(np.float64)
    herb_vectors /= np.maximum(np.linalg.norm(herb_vectors, axis=1, keepdims=True), 1e-12)
    return symptom_vectors, herb_vectors


def validate_submission(path, test, num_items):
    observed = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != ['user_id', 'item_ids']:
            raise ValueError('提交文件表头不正确')
        for row in reader:
            uid = int(row['user_id'])
            items = json.loads(row['item_ids'])
            if uid in observed:
                raise ValueError(f'提交文件包含重复 user_id: {uid}')
            if (len(items) != 5 or len(set(items)) != 5 or
                    any(type(item) is not int or not 0 <= item < num_items for item in items)):
                raise ValueError(f'user_id={uid} 的推荐不合法')
            observed[uid] = items
    if set(observed) != set(test):
        raise ValueError('提交文件未精确覆盖全部测试 user_id')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def run(args):
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError('输出目录非空，请更换 --output-dir，避免覆盖已生成的结果')
    if args.smoothing <= 0 or args.pair_weight < 0 or args.semantic_beta < 0:
        raise ValueError('平滑系数必须为正，其余系数不能为负')

    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    train_ids = sorted(labels)
    fitted = fit(features, labels, train_ids, len(symptoms), len(herbs), args.metric_power)
    semantic = load_semantic(args.features_dir)

    predictions = {}
    exact_matches = 0
    for uid in sorted(test):
        predictions[uid], n_exact = recommend_one(
            test[uid], fitted, semantic, args.smoothing, args.pair_weight, args.semantic_beta
        )
        exact_matches += int(n_exact > 0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    submission = args.output_dir / 'submission.csv'
    write_submission(submission, predictions)
    validate_submission(submission, test, len(herbs))

    inputs = [
        args.data_dir / 'user_features.csv',
        args.data_dir / 'items.csv',
        args.data_dir / 'symptoms.csv',
        args.data_dir / 'train_interactions.csv',
        args.data_dir / 'test.csv',
        args.features_dir / 'symptom_bge.npz',
        args.features_dir / 'herb_bge.npz',
    ]
    metadata = {
        'algorithm': 'hierarchical symptom statistics with BGE backoff',
        'parameters': {
            'metric_power': args.metric_power,
            'smoothing': args.smoothing,
            'pair_weight': args.pair_weight,
            'semantic_beta': args.semantic_beta,
        },
        'train_records': len(train_ids),
        'test_records': len(test),
        'exact_test_signature_matches': exact_matches,
        'submission_rows': len(predictions),
        'submission_sha256': sha256(submission),
        'input_sha256': {path.name: sha256(path) for path in inputs},
    }
    (args.output_dir / 'run_metadata.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print(f'生成并验证完成: {submission}')
    print(f'测试行数: {len(predictions)}')
    print(f'完全匹配历史症状组合: {exact_matches}')
    print(f'SHA256: {metadata["submission_sha256"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='中药处方 Top-5 层次统计推荐器')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--features-dir', type=Path, default=ROOT / 'features')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'result_final')
    parser.add_argument('--metric-power', type=float, default=0.5)
    parser.add_argument('--smoothing', type=float, default=3.0)
    parser.add_argument('--pair-weight', type=float, default=0.75)
    parser.add_argument('--semantic-beta', type=float, default=0.4)
    run(parser.parse_args())
