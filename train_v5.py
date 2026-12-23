"""Train controlled SAINT+ ablations and save predictions aligned by row_id."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from dataset_v5 import RiiidDataset
from model_v5 import SAINTPlus, V4Baseline
from config_v5 import env_flag, prepared_directory, run_directory


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    E = os.environ.get
    parser.add_argument('--data', type=Path, default=prepared_directory())
    parser.add_argument('--out', type=Path, default=run_directory())
    parser.add_argument('--train', type=Path, default=E('RIIID_TRAIN'))
    parser.add_argument('--val', type=Path, default=E('RIIID_VAL'))
    parser.add_argument('--tags', type=Path, default=E('RIIID_TAGS'))
    parser.add_argument('--epochs', type=int, default=int(E('RIIID_EPOCHS', 20)))
    parser.add_argument('--batch-size', type=int, default=int(E('RIIID_BATCH', 128)))
    parser.add_argument('--accum-steps', type=int, default=int(E('RIIID_ACCUM', 1)))
    parser.add_argument('--workers', type=int, default=int(E('RIIID_WORKERS', 0)))
    parser.add_argument('--d-model', type=int, default=int(E('RIIID_DMODEL', 256)))
    parser.add_argument('--heads', type=int, default=int(E('RIIID_HEADS', 8)))
    parser.add_argument('--layers', type=int, default=int(E('RIIID_LAYERS', 4)))
    parser.add_argument('--dropout', type=float, default=float(E('RIIID_DROPOUT', 0.2)))
    parser.add_argument('--feature-dropout', type=float, default=float(E('RIIID_FEATURE_DROPOUT', 0)))
    parser.add_argument('--lr', type=float, default=float(E('RIIID_LR', 3e-4)))
    parser.add_argument('--weight-decay', type=float, default=float(E('RIIID_WD', 0.01)))
    parser.add_argument('--patience', type=int, default=int(E('RIIID_PATIENCE', 5)))
    parser.add_argument('--seed', type=int, default=int(E('RIIID_SEED', 42)))
    parser.add_argument('--architecture', choices=['v4', 'v5'], default=E('RIIID_ARCH', 'v5'))
    parser.add_argument('--warmup-steps', type=int, default=int(E('RIIID_WARMUP', 1000)))
    parser.add_argument('--min-lr-ratio', type=float, default=float(E('RIIID_MIN_LR_RATIO', 0.02)))
    parser.add_argument('--train-probe', type=int, default=int(E('RIIID_TRAIN_PROBE', 512)))
    parser.add_argument('--drop-last', action='store_true', default=env_flag('RIIID_DROP_LAST', False))
    parser.add_argument('--no-lstm', action='store_true', default=not env_flag('RIIID_LSTM'))
    parser.add_argument('--no-time-attn', action='store_true', default=not env_flag('RIIID_TIME_ATTN'))
    parser.add_argument('--no-answer', action='store_true', default=not env_flag('RIIID_ANSWER'))
    parser.add_argument('--no-rolling', action='store_true', default=not env_flag('RIIID_ROLLING'))
    parser.add_argument('--no-amp', action='store_true', default=not env_flag('RIIID_AMP'))
    parser.add_argument('--rolling-set', choices=['base11', 'v4', 'v5', 'recency'], default=E('RIIID_ROLLING_SET', 'v5'))
    parser.add_argument('--threads', type=int, default=int(E('RIIID_THREADS', 0)))
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.accum_steps < 1 or args.patience < 1 or args.workers < 0:
        parser.error('epochs, batch-size, patience must be positive; workers must be nonnegative')
    if args.heads < 1 or args.d_model < 1 or args.d_model % args.heads or args.layers < 1:
        parser.error('d-model must be divisible by heads; layers must be positive')
    if args.warmup_steps < 0 or args.train_probe < 0 or not 0 <= args.min_lr_ratio <= 1:
        parser.error('warmup-steps and train-probe must be nonnegative; min-lr-ratio must be in [0, 1]')
    if not 0 <= args.feature_dropout < 1:
        parser.error('feature-dropout must be in [0, 1)')
    if args.architecture == 'v4' and (not args.no_answer or args.no_rolling or args.feature_dropout):
        parser.error('The v4 baseline requires --no-answer, rolling enabled and feature-dropout=0')
    return args


def split_path(data, split, storage):
    if storage == 'npy':
        return data / f'{split}_v5'
    if storage == 'npz':
        return data / f'{split}_v5.npz'
    directory = data / f'{split}_v5'
    return directory if directory.is_dir() else data / f'{split}_v5.npz'


def learning_rate_factor(step, total_steps, warmup_steps, min_lr_ratio):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + np.cos(np.pi * progress))


@torch.no_grad()
def evaluate(model, loader, device, amp, description):
    model.eval()
    predictions, targets, ids = [], [], []
    loss_sum, count = 0.0, 0
    for raw in tqdm(loader, desc=description, leave=False):
        batch = {key: value.to(device, non_blocking=True) for key, value in raw.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(batch).float()
        mask = batch['loss_mask']
        selected = logits[mask]
        loss_sum += nn.functional.binary_cross_entropy_with_logits(selected, batch['target'][mask], reduction='sum').item()
        count += mask.sum().item()
        predictions.append(selected.sigmoid().cpu().numpy())
        targets.append(batch['target'][mask].cpu().numpy())
        ids.append(batch['row_id'][mask].cpu().numpy())
    prediction, target, row_id = map(np.concatenate, (predictions, targets, ids))
    auc = float(roc_auc_score(target, prediction)) if len(np.unique(target)) == 2 else None
    metrics = dict(loss=loss_sum / count, auc=auc,
                   accuracy=float(accuracy_score(target, prediction >= 0.5)),
                   mean_prediction=float(prediction.mean()), positive_rate=float(target.mean()))
    return metrics, prediction, target, row_id


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'history.json').exists() or (args.out / 'best.pt').exists():
        raise FileExistsError('Output already contains a run; choose a new --out directory')
    if args.threads:
        torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = device.type == 'cuda' and not args.no_amp
    metadata = json.loads((args.data / 'metadata.json').read_text(encoding='utf-8'))
    feature_count = {'base11': 11, 'v4': 20, 'v5': 31, 'recency': 43}[args.rolling_set]
    storage = metadata['config'].get('storage')
    train_data = RiiidDataset(args.train or split_path(args.data, 'train', storage), feature_count)
    val_data = RiiidDataset(args.val or split_path(args.data, 'val', storage), feature_count)
    loaders = [DataLoader(data, batch_size=args.batch_size, shuffle=(i == 0),
                          num_workers=args.workers, pin_memory=device.type == 'cuda',
                          drop_last=args.drop_last and i == 0,
                          persistent_workers=args.workers > 0)
               for i, data in enumerate((train_data, val_data))]
    tags = torch.from_numpy(np.load(args.tags or args.data / 'question_tags.npy', allow_pickle=False))
    model_config = dict(num_feats=feature_count,
                        d_model=args.d_model, num_heads=args.heads, num_layers=args.layers,
                        dropout=args.dropout, use_lstm=not args.no_lstm,
                        use_time_attn=not args.no_time_attn)
    if args.architecture == 'v4':
        model = V4Baseline(tags, **model_config).to(device)
    else:
        model_config.update(use_answer=not args.no_answer, use_rolling=not args.no_rolling,
                            feature_dropout=args.feature_dropout)
        model = SAINTPlus(tags, **model_config).to(device)
    print(f'Device: {device} | AMP: {amp} | parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M', flush=True)
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)} (using one GPU)', flush=True)
    print(f'Train: {len(train_data)} windows | val: {len(val_data)} windows | rolling: {feature_count}', flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if not len(loaders[0]):
        raise ValueError('Empty training loader; decrease batch-size or disable drop-last')
    steps = math.ceil(len(loaders[0]) / args.accum_steps) * args.epochs
    warmup = min(args.warmup_steps, max(0, steps - 1))
    print(f'Architecture: {args.architecture} | effective batch: {args.batch_size * args.accum_steps} | optimizer steps: {steps} | warmup: {warmup}', flush=True)

    def schedule(step):
        return learning_rate_factor(step, steps, warmup, args.min_lr_ratio)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    criterion = nn.BCEWithLogitsLoss(reduction='none')
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    expected_mask = val_data.data['loss_mask']
    expected_ids = val_data.data['row_id'][expected_mask].astype(np.int64)
    expected_y = val_data.data['target'][expected_mask].astype(np.int8)
    if len(np.unique(expected_ids)) != len(expected_ids):
        raise ValueError('Duplicate validation targets')
    if len(np.unique(expected_y)) != 2:
        raise ValueError('Validation needs both classes to measure AUC')
    digest = hashlib.sha256()
    order = np.argsort(expected_ids)
    digest.update(expected_ids[order].tobytes())
    digest.update(expected_y[order].tobytes())
    frozen_holdout = metadata.get('frozen_holdout')
    if frozen_holdout and digest.hexdigest() != frozen_holdout['validation_signature']:
        raise ValueError('Validation targets differ from the frozen holdout manifest')
    history = dict(config=config, model_config=model_config, data_metadata=metadata,
                   validation_signature=digest.hexdigest(), epochs=[], best_auc=None,
                   device=str(device), torch_version=torch.__version__)
    history['optimizer_steps_per_epoch'] = math.ceil(len(loaders[0]) / args.accum_steps)
    history['warmup_steps'] = warmup
    probe_loader = None
    if args.train_probe:
        probe_indices = np.random.RandomState(args.seed).choice(len(train_data), min(args.train_probe, len(train_data)), replace=False)
        probe_loader = DataLoader(Subset(train_data, probe_indices), batch_size=args.batch_size,
                                  num_workers=0, pin_memory=device.type == 'cuda')
    best, bad = -float('inf'), 0
    completed_steps = 0
    loss_normalizer = args.batch_size * train_data.data['target'].shape[1]
    for epoch in range(args.epochs):
        start = time.time()
        model.train()
        train_sum, train_count = 0.0, 0
        accumulated_count = 0
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(loaders[0], desc=f'Epoch {epoch + 1:02d}/{args.epochs:02d} [Train]')
        for batch_index, raw in enumerate(progress):
            batch = {k: v.to(device, non_blocking=True) for k, v in raw.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(batch).float()
            mask = batch['loss_mask']
            loss_sum = criterion(logits[mask], batch['target'][mask]).sum()
            count = mask.sum().item()
            loss = loss_sum / count
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            scaler.scale(loss_sum / loss_normalizer).backward()
            accumulated_count += count
            if (batch_index + 1) % args.accum_steps == 0 or batch_index + 1 == len(loaders[0]):
                scaler.unscale_(optimizer)
                # Weight targets equally across microbatches with different amounts of padding.
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(loss_normalizer / accumulated_count)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_scale:
                    scheduler.step()
                    completed_steps += 1
                optimizer.zero_grad(set_to_none=True)
                accumulated_count = 0
            train_sum += loss_sum.item()
            train_count += count
            progress.set_postfix(loss=f'{loss.item():.4f}')
        metrics, pred, target, row_id = evaluate(model, loaders[1], device, amp, f'Epoch {epoch + 1:02d} [Valid]')
        auc = metrics['auc']
        record = dict(epoch=epoch + 1, train_loss=train_sum / train_count,
                      val_loss=metrics['loss'], val_auc=auc, val_acc=metrics['accuracy'],
                      val_mean_prediction=metrics['mean_prediction'], val_positive_rate=metrics['positive_rate'],
                      lr=optimizer.param_groups[0]['lr'], optimizer_steps=completed_steps)
        if probe_loader is not None:
            train_metrics, _, _, _ = evaluate(model, probe_loader, device, amp, 'Train probe')
            record.update(train_probe_auc=train_metrics['auc'], train_probe_loss=train_metrics['loss'])
        record['seconds'] = time.time() - start
        history['epochs'].append(record)
        if auc > best:
            best, bad = auc, 0
            history['best_epoch'] = epoch + 1
            torch.save(dict(state_dict=model.state_dict(), model_config=model_config,
                            architecture=args.architecture, config=config, epoch=epoch + 1, val_auc=auc,
                            validation_signature=history['validation_signature']), args.out / 'best.pt')
            np.savez_compressed(args.out / 'val_predictions.npz', row_id=row_id,
                                target=target, prediction=pred)
        else:
            bad += 1
        history['best_auc'] = best
        (args.out / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        print(json.dumps(record), flush=True)
        if bad >= args.patience:
            break


if __name__ == '__main__':
    main()
