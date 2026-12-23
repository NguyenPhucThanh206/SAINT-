import os
import json
import math
import random
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score
from tqdm import tqdm

from dataset_v3 import RiiidDataset
from model_v4 import SAINTPlus

# ====================== CẤU HÌNH (đổi bằng biến môi trường, không cần sửa code) ======================
E = os.environ.get
RUN_NAME = E('RIIID_RUN', 'v4')                       # tên lần chạy -> đặt tên file kết quả (để ablation / blend)
TRAIN_PATH = E('RIIID_TRAIN', 'train_v4.npz')
VAL_PATH = E('RIIID_VAL', 'val_v4.npz')
TAGS_PATH = E('RIIID_TAGS', 'question_tags.npy')
SEED = int(E('RIIID_SEED', 42))
EPOCHS = int(E('RIIID_EPOCHS', 20))
BATCH_SIZE = int(E('RIIID_BATCH', 128))
LR = float(E('RIIID_LR', 3e-4))
WEIGHT_DECAY = float(E('RIIID_WD', 0.01))
DROPOUT = float(E('RIIID_DROPOUT', 0.2))              # v3 dùng 0.1 và bị overfit nhẹ từ epoch ~12
USE_LSTM = E('RIIID_LSTM', '1') == '1'                # '0' = tắt nhánh LSTM (ablation)
USE_TIME_ATTN = E('RIIID_TIME_ATTN', '1') == '1'      # '0' = tắt chú ý nhận biết thời gian (ablation)
WARMUP_STEPS = 1000
MIN_LR_RATIO = 0.02
EARLY_STOP_PATIENCE = int(E('RIIID_PATIENCE', 5))
USE_AMP = True
# ====================================================================================================


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def forward_batch(model, batch, device):
    b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    logits = model(
        b['exercise_id'], b['correctness'], b['elapsed_time'], b['lag_time'],
        b['part'], b['had_explanation'], b['difficulty'], b['user_acc'],
        b['time_min'], b['feats'], b['bstart'],
    )
    return logits.float(), b


def train():
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = USE_AMP and device.type == "cuda"

    train_dataset = RiiidDataset(TRAIN_PATH)
    val_dataset = RiiidDataset(VAL_PATH)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,   # KHÔNG shuffle: để trộn dự đoán sau này
                            num_workers=2, pin_memory=True)

    question_tags = torch.from_numpy(np.load(TAGS_PATH))
    num_feats = train_dataset.data['feats'].shape[-1]
    model = SAINTPlus(question_tags=question_tags, num_feats=num_feats, dropout=DROPOUT,
                      use_lstm=USE_LSTM, use_time_attn=USE_TIME_ATTN).to(device)
    cfg = dict(run=RUN_NAME, seed=SEED, epochs=EPOCHS, batch=BATCH_SIZE, lr=LR, wd=WEIGHT_DECAY,
               dropout=DROPOUT, lstm=USE_LSTM, time_attn=USE_TIME_ATTN, num_feats=int(num_feats),
               seq_len=int(train_dataset.data['exercise_id'].shape[1]))
    print("CẤU HÌNH:", cfg)
    print(f"Số tham số: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    criterion = nn.BCEWithLogitsLoss(reduction='none')
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = EPOCHS * len(train_loader)

    def lr_lambda(step):
        if step < WARMUP_STEPS:
            return (step + 1) / WARMUP_STEPS
        prog = min(1.0, (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS))
        return MIN_LR_RATIO + (1 - MIN_LR_RATIO) * 0.5 * (1 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    best_auc, bad_epochs = 0.0, 0
    history = {"config": cfg, "train_loss": [], "val_loss": [], "val_acc": [], "val_auc": [], "lr": [], "sec": []}
    print(f"\nBắt đầu huấn luyện trên {device.type.upper()} (AMP={use_amp})\n")

    for epoch in range(EPOCHS):
        t0 = time.time()
        model.train()
        loss_sum, tok_sum = 0.0, 0.0
        bar = tqdm(train_loader, desc=f"Vòng {epoch+1:02d}/{EPOCHS:02d} [Train]")
        for batch in bar:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits, b = forward_batch(model, batch, device)
            mask = (b['exercise_id'] != 0).float()
            batch_loss_sum = (criterion(logits, b['correctness'].float()) * mask).sum()
            loss = batch_loss_sum / (mask.sum() + 1e-8)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_sum += batch_loss_sum.item()
            tok_sum += mask.sum().item()
            bar.set_postfix(loss=f"{loss.item():.4f}")
        train_loss = loss_sum / max(tok_sum, 1.0)

        model.eval()
        v_loss_sum, v_tok_sum = 0.0, 0.0
        all_preds, all_trues = [], []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Vòng {epoch+1:02d}/{EPOCHS:02d} [Valid]", leave=False):
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    logits, b = forward_batch(model, batch, device)
                mask = (b['exercise_id'] != 0)
                v_loss_sum += (criterion(logits, b['correctness'].float()) * mask.float()).sum().item()
                v_tok_sum += mask.float().sum().item()
                all_preds.append(torch.sigmoid(logits)[mask].cpu().numpy())
                all_trues.append(b['correctness'][mask].cpu().numpy())

        val_loss = v_loss_sum / max(v_tok_sum, 1.0)
        val_preds = np.concatenate(all_preds)
        val_trues = np.concatenate(all_trues)
        acc = accuracy_score(val_trues, (val_preds >= 0.5).astype(int))
        try:
            auc = roc_auc_score(val_trues, val_preds)
        except ValueError:
            auc = 0.5

        history["train_loss"].append(train_loss); history["val_loss"].append(val_loss)
        history["val_acc"].append(acc); history["val_auc"].append(auc)
        history["lr"].append(optimizer.param_groups[0]['lr']); history["sec"].append(time.time() - t0)
        print(f"Tổng kết vòng {epoch+1:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} "
              f"| Acc: {acc*100:.2f}% | AUC: {auc:.4f} | {time.time()-t0:.0f}s")

        if auc > best_auc:
            best_auc, bad_epochs = auc, 0
            torch.save(model.state_dict(), f"best_{RUN_NAME}.pt")
            np.save(f"val_preds_{RUN_NAME}.npy", np.stack([val_trues, val_preds]))
            print(f"  -> Lưu mô hình tốt nhất (AUC={best_auc:.4f})\n")
        else:
            bad_epochs += 1
            print()
            if bad_epochs >= EARLY_STOP_PATIENCE:
                print(f"Dừng sớm: AUC không cải thiện sau {EARLY_STOP_PATIENCE} vòng.")
                break
        history["best_auc"] = best_auc
        with open(f"history_{RUN_NAME}.json", "w") as f:
            json.dump(history, f, indent=2)

    history["best_auc"] = best_auc
    with open(f"history_{RUN_NAME}.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"Hoàn tất [{RUN_NAME}]. AUC tốt nhất: {best_auc:.4f}")


if __name__ == "__main__":
    train()
