# Train SAINT+ v5 trên Kaggle

## Lần chạy tiếp theo với 30M dòng

Import `kaggle_saint_plus_v5.ipynb` mới trong archive, thêm dataset Riiid, bật GPU
rồi Run All. Cell cấu hình mặc định `EXPERIMENT = '30m_base'`. Profile này giữ
thiết lập của `v5_regularized` ở lần trước và tăng dữ liệu train lên 30M dòng.
Nếu lần đạt 0.7902 đã thay đổi tham số, cần áp dụng cùng thay đổi cho cả hai profile.

Sau khi chạy xong, dùng Save Version để lưu kết quả. Tải file
`debug_30m_base_seed42.zip` trong Outputs. Nó chứa history, metadata, dự đoán và
manifest validation. Checkpoint tốt nhất nằm trong thư mục run.

Tiếp theo dùng một session mới, đổi thành `EXPERIMENT = '30m_recency'`, rồi Run All.
Profile này dùng 43 features thay vì 31. Tải `debug_30m_recency_seed42.zip`. Hai
session có thể tự tái tạo cùng validation từ CSV gốc. Session riêng giúp tránh giữ
cả hai bộ dữ liệu đã xử lý lớn trong cùng working directory.

Validation được cố định theo 15M dòng đầu, 20% user, seed 42. Manifest phải có
**2.864.622 target, 11.806 user** với dữ liệu cuộc thi gốc. Mọi tương tác bổ sung
của user validation sau dòng 15M được loại khỏi phần train mở rộng. History ghi
`validation_signature` và trainer kiểm tra nó khớp manifest trước khi train.

12 features mới gồm thời gian từ lần gặp gần nhất của câu/part/tag, cờ đã gặp câu,
kết quả lần làm câu gần nhất, accuracy 10 tương tác gần nhất theo part/tag kèm số
mẫu, và số lần trả lời sai liên tiếp. Tất cả chỉ cập nhật sau bundle hoàn tất.
Các đầu vào `nn_`, history 200, model, dropout, LR và seed giữ cùng cấu hình giữa hai
profile. Chỉ nhóm recency/rolling mới được thêm vào `30m_recency`.

Hai lần đều dùng epochs=20 và cùng lịch cosine theo tỷ lệ tiến độ. Đọc thêm dữ liệu
làm số optimizer updates mỗi epoch tăng, nên thời gian và tổng updates sẽ tăng.
Không so AUC giữa các tập validation khác signature. Chưa có kết quả GPU của hai
profile mới để kết luận mức tăng AUC.

RAM preprocessing vẫn phụ thuộc dataframe và mảng trung gian. Mảng feature 31/43
cột được ghi lên đĩa và tính theo khối user. Nếu thiếu RAM, đổi `NROWS` thành
20.000.000 cho cả hai profile và đổi tên run/thư mục dữ liệu để ghi nhận cấu hình.
Giữ `RIIID_HOLDOUT_ROWS=15000000`.

## Các cấu hình đối chứng

Cách nhanh nhất: import **kaggle_saint_plus_v5.ipynb** vào Kaggle. Notebook chứa
toàn bộ mã nguồn cần thiết. Thêm dataset Riiid có `train.csv` và `questions.csv`,
bật GPU trong Settings, rồi Run All. Không cần thêm references để chạy v5.

Các profile đối chứng dùng **15 triệu dòng, user split và seed 42**
giống lần v4 đạt AUC 0.78924. Cell cấu hình có ba profile. Chọn `EXPERIMENT` rồi
chạy các cell tiếp theo.

| Profile | Dữ liệu và mô hình |
| --- | --- |
| `30m_base` | Mặc định. 30M dòng, validation cố định từ 15M, 31 features và model v5 |
| `30m_recency` | Cùng 30M và validation, bổ sung 12 features recency/rolling, tổng 43 |
| `v4_control` | Forward v4, 20 features, item statistics và chunk giống v4, batch 128 |
| `v5_matched` | Cùng preprocessing v4, thêm model/answer history và 31 features v5, batch 128 |
| `v5_regularized` | Đối chiếu 15M. Cross-fit item statistics, cửa sổ chồng ngữ cảnh, feature dropout 0.1, batch 64 × accumulation 2 |

Đối chứng `v4_control` cho phép kiểm tra lại mức 0.789 trên cùng tập dữ liệu. Khi
so sánh profile, giữ 15M dòng và user split. Mỗi profile có thư mục output riêng.
Mức feature dropout 0.1 là lựa chọn cần đo bằng ablation, chưa có kết quả GPU cho
bản sửa này. Trainer dùng một GPU và tự bật AMP.

Nếu muốn upload file `.py` thay vì notebook, giải nén `saint_plus_v5_kaggle.zip`
thành Kaggle Dataset rồi thêm vào notebook. Không cần upload CSV train trong gói
mã nguồn. Sau khi xác định thư mục code trên Kaggle, chạy trong một cell:

```python
import os
import subprocess
import sys
from pathlib import Path

# Sửa tên dataset theo tên bạn upload.
CODE_DIR = Path('/kaggle/input/saint-plus-v5-code')
os.environ.update({
    'RIIID_DIR': '/kaggle/input/riiid-test-answer-prediction',
    'RIIID_OUT': '/kaggle/working/artifacts/v5',
    'RIIID_DATA': '/kaggle/working/artifacts/v5',
    'RIIID_STORAGE': 'npy',
    'RIIID_NROWS': '15000000',
    'RIIID_MAXLEN': '200',
    'RIIID_TARGETLEN': '100',
    'RIIID_SPLIT': 'user',
    'RIIID_WINDOW_MODE': 'overlap',
    'RIIID_ITEM_STATS': 'crossfit',
    'RIIID_BUILD_ROLLING': 'v5',
    'RIIID_RUN': 'v5_regularized_15m_seed42',
    'RIIID_BATCH': '64',
    'RIIID_ACCUM': '2',
    'RIIID_FEATURE_DROPOUT': '0.1',
    'RIIID_WORKERS': '2',
    'RIIID_EPOCHS': '20',
})
subprocess.run([sys.executable, '-u', str(CODE_DIR / 'preprocess_v5.py')], check=True)
subprocess.run([sys.executable, '-u', str(CODE_DIR / 'train_v5.py')], check=True)
```

Khi không đặt `RIIID_DIR`, code tự tìm cặp CSV trong `/kaggle/input`, bao gồm cả
đường dẫn `/kaggle/input/competitions/riiid-test-answer-prediction`. Nếu thêm nhiều
bản CSV, đặt rõ thư mục cần dùng. Các đối số CLI vẫn có ưu tiên hơn biến môi trường.

| Biến | Ý nghĩa / mặc định |
| --- | --- |
| `RIIID_DIR` | Thư mục CSV đầu vào; tự tìm trên Kaggle |
| `RIIID_OUT` | Thư mục preprocessing, mặc định `/kaggle/working/artifacts/v5` |
| `RIIID_DATA` | Thư mục dữ liệu để train; mặc định dùng `RIIID_OUT` |
| `RIIID_STORAGE` | `npy` trên Kaggle, `npz` khi chạy local |
| `RIIID_NROWS` | Mặc định 15.000.000; `0` đọc toàn bộ và cần nhiều RAM |
| `RIIID_HOLDOUT` | Đường dẫn manifest `.npz`, notebook tự tạo nếu chưa có |
| `RIIID_HOLDOUT_ROWS` | Mốc nguồn để cố định user/target, notebook dùng 15.000.000 |
| `RIIID_MAXLEN`, `RIIID_TARGETLEN` | Độ dài chuỗi/ngân sách target, mặc định 200/100 |
| `RIIID_SPLIT`, `RIIID_VAL_FRAC`, `RIIID_SEED` | `user`, `0.2`, `42` |
| `RIIID_WINDOW_MODE` | `overlap` hoặc `v4`. `v4` dùng chunk gốc và yêu cầu user split |
| `RIIID_ITEM_STATS` | `crossfit` hoặc `v4` cho đối chứng |
| `RIIID_BUILD_ROLLING` | `v4` tạo 20, `v5` tạo 31, `recency` tạo 43 features |
| `RIIID_RUN` | Tên run, mặc định `v5` |
| `RIIID_RUN_OUT` | Ghi đè thư mục run; mặc định `/kaggle/working/runs/<RIIID_RUN>` |
| `RIIID_TRAIN`, `RIIID_VAL`, `RIIID_TAGS` | Ghi đè đường dẫn từng input train; cần schema v5 |
| `RIIID_EPOCHS`, `RIIID_BATCH`, `RIIID_WORKERS` | Script: 20/128/0; notebook đặt batch 64 và workers 2 |
| `RIIID_ACCUM` | Tích lũy gradient, notebook regularized dùng 2. Batch 32 nên dùng 4 để giữ effective batch 128 |
| `RIIID_ARCH`, `RIIID_DROP_LAST` | `v4`/`v5` và bỏ batch cuối. Profile đối chứng tự cấu hình |
| `RIIID_WARMUP`, `RIIID_MIN_LR_RATIO` | 1000 lần optimizer cập nhật, LR tối thiểu bằng 0.02 × LR đầu |
| `RIIID_FEATURE_DROPOUT` | Script mặc định 0, profile regularized đặt 0.1 |
| `RIIID_TRAIN_PROBE` | Đánh giá cùng một mẫu train ở eval mode mỗi epoch, mặc định 512 cửa sổ |
| `RIIID_LR`, `RIIID_WD`, `RIIID_DROPOUT`, `RIIID_PATIENCE` | `0.0003`, `0.01`, `0.2`, `5` |
| `RIIID_DMODEL`, `RIIID_HEADS`, `RIIID_LAYERS` | 256/8/4 |
| `RIIID_LSTM`, `RIIID_TIME_ATTN`, `RIIID_ANSWER`, `RIIID_ROLLING`, `RIIID_AMP` | `1` bật, `0` tắt; mặc định đều bật |
| `RIIID_ROLLING_SET` | `base11`, `v4` (20), `v5` (31, mặc định), `recency` (43) |

Outputs trong thư mục run gồm `best.pt`, `history.json`, `val_predictions.npz`.
Checkpoint chứa state_dict, model_config, config, epoch và AUC. Dùng Save Version /
Run All trên Kaggle để giữ outputs. Không tự ghi đè run đã tồn tại: đổi tên run cho
thí nghiệm mới. Notebook dùng lại dữ liệu preprocessing khi cấu hình khớp metadata;
nếu đổi split/số dòng/độ dài, chọn thư mục dữ liệu mới.

`.npy` được ghi trực tiếp lên đĩa và đọc bằng memory map, nhưng bước tính features
vẫn dùng RAM cho dataframe và mảng trung gian. Features theo tag được tính từng khối
user để giảm bộ nhớ tạm. Nếu thiếu RAM, chạy với số dòng nhỏ hơn và so sánh cả baseline
trên cùng số dòng. Chưa có resume huấn luyện giữa các session. Đây là notebook
train offline, chưa phải notebook submission với suy luận online.

Theo dõi `train_probe_auc` và `train_probe_loss` bên cạnh validation. Loss train
trong lúc cập nhật có dropout nên không hoàn toàn tương đương loss eval. History
còn ghi số optimizer steps và độ lệch giữa `val_mean_prediction` với
`val_positive_rate`. Early stopping giữ checkpoint AUC tốt nhất. Tăng patience
không tự khắc phục overfit khi validation đã giảm.

Sau khi chỉnh source local, tạo lại notebook và gói ZIP bằng:
`python -X utf8 build_kaggle_package.py`.
