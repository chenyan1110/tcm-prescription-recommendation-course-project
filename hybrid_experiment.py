"""直接分类头与中药 BGE 语义共享头的混合模型。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression

from data import load_data
from metrics import f1_at_5
from neural_experiment import asymmetric_loss, make_features, make_targets


ROOT = Path(__file__).resolve().parent


class HybridRecommender(nn.Module):
    def __init__(self, input_dim, herb_vectors, hidden, semantic_dim, dropout, prevalence):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.direct = nn.Linear(hidden, len(herb_vectors))
        self.query_projection = nn.Linear(hidden, semantic_dim, bias=False)
        self.herb_projection = nn.Linear(herb_vectors.shape[1], semantic_dim, bias=False)
        self.register_buffer('herb_vectors', herb_vectors)
        self.semantic_scale = nn.Parameter(torch.tensor(-2.0))
        with torch.no_grad():
            bias = torch.logit(torch.as_tensor(prevalence).clamp(1e-4, 1 - 1e-4))
            self.direct.bias.copy_(bias)

    def forward(self, x):
        hidden = self.encoder(x)
        direct = self.direct(hidden)
        query = F.normalize(self.query_projection(hidden), dim=1)
        herbs = F.normalize(self.herb_projection(self.herb_vectors), dim=1)
        semantic = query @ herbs.T
        return direct + self.semantic_scale.exp().clamp(max=10) * semantic


def get_domain_weights(x_train, x_val, num_symptoms, seed):
    x = np.concatenate((x_train[:, :num_symptoms], x_val[:, :num_symptoms]), axis=0)
    y = np.concatenate((np.zeros(len(x_train), dtype=np.int64), np.ones(len(x_val), dtype=np.int64)))
    model = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
    model.fit(x, y)
    p = model.predict_proba(x[:len(x_train)])[:, 1]
    ratio = p / np.maximum(1 - p, 1e-6) * len(x_train) / len(x_val)
    ratio = np.clip(ratio, 0.25, 4.0)
    return (ratio / ratio.mean()).astype(np.float32)


@torch.inference_mode()
def predict(model, x, user_ids, batch_size):
    model.eval()
    result = {}
    for start in range(0, len(x), batch_size):
        scores = model(x[start:start + batch_size]).cpu().numpy()
        top = np.argsort(-scores, axis=1, kind='stable')[:, :5]
        result.update({uid: row.tolist() for uid, row in zip(user_ids[start:start + batch_size], top)})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=2027)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=7)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--semantic-dim', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--domain-weight', action='store_true')
    parser.add_argument('--semantic-l2', type=float, default=1e-4)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'hybrid_validation')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    features, labels, _, herbs, symptoms = load_data(ROOT / 'data')
    ids = sorted(labels)
    cut = int(round(len(ids) * 0.8))
    train_ids, val_ids = ids[:cut], ids[cut:]
    symptom_vectors = np.load(ROOT / 'features' / 'symptom_bge.npz', allow_pickle=False)['vectors'].astype(np.float32)
    herb_vectors = np.load(ROOT / 'features' / 'herb_bge.npz', allow_pickle=False)['vectors'].astype(np.float32)
    herb_vectors /= np.maximum(np.linalg.norm(herb_vectors, axis=1, keepdims=True), 1e-8)
    x_train_np = make_features(features, train_ids, symptom_vectors, len(symptoms))
    x_val_np = make_features(features, val_ids, symptom_vectors, len(symptoms))
    x_train = torch.from_numpy(x_train_np)
    x_val = torch.from_numpy(x_val_np)
    y_train = torch.from_numpy(make_targets(labels, train_ids, len(herbs)))
    prevalence = y_train.mean(dim=0).numpy()
    weights = (get_domain_weights(x_train_np, x_val_np, len(symptoms), args.seed)
               if args.domain_weight else np.ones(len(train_ids), dtype=np.float32))
    weights = torch.from_numpy(weights)

    model = HybridRecommender(x_train.shape[1], torch.from_numpy(herb_vectors), args.hidden,
                              args.semantic_dim, args.dropout, prevalence)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=args.semantic_l2)
    rng = np.random.default_rng(args.seed)
    truth = {uid: labels[uid] for uid in val_ids}
    best_score, best_epoch, best_state = -1.0, 0, None
    history = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_ids))
        total = 0.0
        for start in range(0, len(order), args.batch_size):
            idx = torch.as_tensor(order[start:start + args.batch_size], dtype=torch.long)
            logits = model(x_train[idx])
            loss = asymmetric_loss(logits, y_train[idx], gamma_neg=4.0, clip=0.05,
                                   sample_weight=weights[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        predictions = predict(model, x_val, val_ids, args.batch_size)
        value = f1_at_5(predictions, truth)
        record = {'epoch': epoch, 'loss': total / len(train_ids), 'f1_at_5': value,
                  'semantic_scale': model.semantic_scale.exp().item()}
        history.append(record)
        print(json.dumps(record), flush=True)
        if value > best_score:
            best_score, best_epoch = value, epoch
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        elif epoch - best_epoch >= args.patience:
            break

    torch.save({'state_dict': best_state, 'input_dim': x_train.shape[1], 'hidden': args.hidden,
                'semantic_dim': args.semantic_dim, 'dropout': args.dropout,
                'best_epoch': best_epoch, 'best_f1_at_5': best_score, 'args': vars(args)},
               args.output_dir / 'best_model.pt')
    (args.output_dir / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    print(f'best_epoch={best_epoch} best_f1@5={best_score:.6f}', flush=True)


if __name__ == '__main__':
    main()
