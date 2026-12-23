"""Build an uploadable notebook with all training sources embedded."""
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parent
SOURCES = ['config_v5.py', 'features.py', 'features_v4.py', 'features_v5.py',
           'holdout_v5.py', 'features_recency_v5.py',
           'preprocess_v5.py', 'dataset_v5.py', 'model_v4.py', 'model_v5.py',
           'train_v5.py', 'compare_runs.py']


def markdown(source):
    return dict(cell_type='markdown', metadata={}, source=source.splitlines(keepends=True))


def code(source):
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                source=source.splitlines(keepends=True))


def main():
    sources = {name: (ROOT / name).read_text(encoding='utf-8') for name in SOURCES}
    bootstrap = '''from pathlib import Path
import os
import subprocess
import sys
import torch

CODE_DIR = Path('/kaggle/working/saint_plus_v5')
CODE_DIR.mkdir(parents=True, exist_ok=True)
'''
    bootstrap += 'SOURCES = ' + repr(sources) + '\n'
    bootstrap += '''for name, source in SOURCES.items():
    (CODE_DIR / name).write_text(source, encoding='utf-8')
if not torch.cuda.is_available():
    raise RuntimeError('Enable a GPU accelerator in Kaggle notebook settings, then restart the session.')
print('PyTorch:', torch.__version__)
print('GPU:', torch.cuda.get_device_name(0))
print('Code:', CODE_DIR)
'''
    configuration = '''# Mở rộng train, cố định user và target validation từ 15M dòng đầu.
# Tự tìm thư mục chứa train.csv và questions.csv trong /kaggle/input.
sys.path.insert(0, str(CODE_DIR))
from config_v5 import data_directory

EXPERIMENT = '30m_base'  # Lần 1 '30m_base', lần 2 '30m_recency'.
PROFILES = {
    '30m_base': dict(arch='v5', windows='overlap', item_stats='crossfit', build='v5',
                     rolling='v5', answer='1', feature_dropout='0.1', batch='64', accum='2', drop_last='0', nrows=30_000_000),
    '30m_recency': dict(arch='v5', windows='overlap', item_stats='crossfit', build='recency',
                        rolling='recency', answer='1', feature_dropout='0.1', batch='64', accum='2', drop_last='0', nrows=30_000_000),
    # Đối chứng dùng phép forward, 20 features và cách cắt chuỗi của v4.
    'v4_control': dict(arch='v4', windows='v4', item_stats='v4', build='v4',
                       rolling='v4', answer='0', feature_dropout='0', batch='128', accum='1', drop_last='1'),
    # Cùng preprocessing v4, đo gói thay đổi model + features v5.
    'v5_matched': dict(arch='v5', windows='v4', item_stats='v4', build='v5',
                       rolling='v5', answer='1', feature_dropout='0', batch='128', accum='1', drop_last='1'),
    # Đủ dữ liệu, thêm cross-fit, ngữ cảnh chồng lấn và dropout numeric features.
    'v5_regularized': dict(arch='v5', windows='overlap', item_stats='crossfit', build='v5',
                           rolling='v5', answer='1', feature_dropout='0.1', batch='64', accum='2', drop_last='0'),
}
profile = PROFILES[EXPERIMENT]
NROWS = profile.get('nrows', 15_000_000)
RUN_NAME = f'{EXPERIMENT}_seed42'
PREPARED_DIR = f'/kaggle/working/artifacts/{EXPERIMENT}_r3'
HOLDOUT_PATH = '/kaggle/working/holdout_15m_seed42.npz'
os.environ.update({
    'RIIID_DIR': str(data_directory()),
    'RIIID_OUT': PREPARED_DIR,
    'RIIID_DATA': PREPARED_DIR,
    'RIIID_RUN': RUN_NAME,
    'RIIID_RUN_OUT': f'/kaggle/working/runs/{RUN_NAME}',
    'RIIID_NROWS': str(NROWS),
    'RIIID_HOLDOUT': HOLDOUT_PATH,
    'RIIID_HOLDOUT_ROWS': '15000000',
    'RIIID_MAXLEN': '200',
    'RIIID_TARGETLEN': '100',
    'RIIID_SPLIT': 'user',
    'RIIID_WINDOW_MODE': profile['windows'],
    'RIIID_ITEM_STATS': profile['item_stats'],
    'RIIID_BUILD_ROLLING': profile['build'],
    'RIIID_VAL_FRAC': '0.2',
    'RIIID_STORAGE': 'npy',
    'RIIID_SEED': '42',
    'RIIID_EPOCHS': '20',
    'RIIID_BATCH': profile['batch'],
    'RIIID_ACCUM': profile['accum'],
    'RIIID_DROP_LAST': profile['drop_last'],
    'RIIID_ARCH': profile['arch'],
    'RIIID_WORKERS': '2',
    'RIIID_DMODEL': '256',
    'RIIID_HEADS': '8',
    'RIIID_LAYERS': '4',
    'RIIID_LR': '0.0003',
    'RIIID_WD': '0.01',
    'RIIID_DROPOUT': '0.2',
    'RIIID_FEATURE_DROPOUT': profile['feature_dropout'],
    'RIIID_PATIENCE': '5',
    'RIIID_WARMUP': '1000',
    'RIIID_MIN_LR_RATIO': '0.02',
    'RIIID_TRAIN_PROBE': '512',
    'RIIID_AMP': '1',
    'RIIID_LSTM': '1',
    'RIIID_TIME_ATTN': '1',
    'RIIID_ANSWER': profile['answer'],
    'RIIID_ROLLING': '1',
    'RIIID_ROLLING_SET': profile['rolling'],
})
print('Input:', os.environ['RIIID_DIR'])
print('Prepared:', PREPARED_DIR)
print('Run:', os.environ['RIIID_RUN_OUT'])
'''
    prepare = '''import json

prepared = Path(os.environ['RIIID_DATA'])
metadata_path = prepared / 'metadata.json'
if metadata_path.exists():
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    expected = {
        'data_dir': os.environ['RIIID_DIR'], 'csv': 'train.csv',
        'nrows': int(os.environ['RIIID_NROWS']),
        'max_len': int(os.environ['RIIID_MAXLEN']),
        'target_len': int(os.environ['RIIID_TARGETLEN']),
        'split': os.environ['RIIID_SPLIT'],
        'val_frac': float(os.environ['RIIID_VAL_FRAC']),
        'seed': int(os.environ['RIIID_SEED']),
        'storage': os.environ['RIIID_STORAGE'],
        'window_mode': os.environ['RIIID_WINDOW_MODE'],
        'item_stats': os.environ['RIIID_ITEM_STATS'],
        'rolling_set': os.environ['RIIID_BUILD_ROLLING'],
        'holdout': os.environ['RIIID_HOLDOUT'],
        'holdout_anchor_rows': int(os.environ['RIIID_HOLDOUT_ROWS']),
    }
    if (metadata.get('schema_version') != 5 or metadata.get('preprocessing_revision') != 3
            or any(metadata['config'].get(k) != v for k, v in expected.items())):
        raise ValueError('Existing data has another configuration. Choose a new PREPARED_DIR.')
    print('Reusing prepared data with matching configuration:', prepared)
else:
    subprocess.run([sys.executable, '-u', str(CODE_DIR / 'preprocess_v5.py')], check=True)
'''
    train = '''# Có thể chạy lại cell này cho ablation sau khi đổi RUN_NAME/RIIID_RUN_OUT
# và các cờ model ở cell cấu hình. Mỗi run phải dùng thư mục output mới.
subprocess.run([sys.executable, '-u', str(CODE_DIR / 'train_v5.py')], check=True)
'''
    results = '''run_dir = Path(os.environ['RIIID_RUN_OUT'])
history = json.loads((run_dir / 'history.json').read_text(encoding='utf-8'))
print('Best validation AUC:', history['best_auc'])
print('Checkpoint:', run_dir / 'best.pt')
print('Predictions:', run_dir / 'val_predictions.npz')
print('History:', run_dir / 'history.json')

import pandas as pd
display(pd.DataFrame(history['epochs']))

from zipfile import ZipFile, ZIP_DEFLATED
debug_path = Path('/kaggle/working') / f'debug_{RUN_NAME}.zip'
with ZipFile(debug_path, 'w', ZIP_DEFLATED) as bundle:
    for path in [run_dir / 'history.json', run_dir / 'val_predictions.npz',
                 prepared / 'metadata.json', Path(HOLDOUT_PATH)]:
        bundle.write(path, path.name)
print('Download results for comparison:', debug_path)
print('Validation signature:', history['validation_signature'])
print('Frozen validation targets:', history['data_metadata']['frozen_holdout']['n_val'])
'''
    notebook = dict(nbformat=4, nbformat_minor=5,
                    metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                  language_info=dict(name='python', version='3.11')),
                    cells=[markdown('''# SAINT+ v5 — Kaggle training

Import notebook này vào Kaggle, thêm dataset **Riiid Answer Correctness Prediction**
có `train.csv` và `questions.csv`, chọn GPU trong Settings rồi Run All.
Mã nguồn đã nhúng đầy đủ; không cần upload các file `.py` hoặc references.
Không cần tải thêm dependency từ Internet trong notebook.

Chạy `30m_base` trước để đo ảnh hưởng tăng dữ liệu lên 30 triệu dòng. Lần sau chọn
`30m_recency` để thêm 12 rolling features. Validation chọn từ 15 triệu dòng đầu,
user split 20%, seed 42. Manifest lưu danh sách user, row_id và target. Các tương
tác bổ sung của user validation được loại khỏi phần dữ liệu mở rộng.

Thiết lập model được lấy từ profile `v5_regularized` đã cung cấp ở lần trước.
Nếu lần đạt AUC 0.7902 có thay đổi cấu hình, cần áp dụng cùng thay đổi cho hai profile.

Profile mặc định dùng batch 64, tích lũy 2 bước để có effective batch 128, AMP,
một GPU. Nếu giảm batch xuống 32, tăng accumulation lên 4 để giữ effective batch.
Preprocessing 30M cần RAM cho dataframe và thống kê. Mảng rolling được ghi vào file
tạm trên đĩa, tag/recency được tính theo các khối user. Nếu thiếu RAM, có thể chạy
hai profile với cùng 20M dòng bằng cách đổi NROWS, giữ mốc holdout 15M.
'''), code(bootstrap), markdown('## 1. Cấu hình'), code(configuration),
                           markdown('## 2. Preprocess trên CPU\nLưu `.npy` trong working; trainer đọc memory map để giảm RAM.'),
                           code(prepare), markdown('## 3. Train trên GPU'), code(train),
                           markdown('## 4. Kết quả\nDùng Save Version / Run All để lưu outputs của notebook sau khi train.'),
                           code(results), markdown('''## Lần chạy tiếp theo

Sau `30m_base`, Save Version để lưu outputs. Tải `debug_30m_base_seed42.zip`.
Sau đó chọn `EXPERIMENT = '30m_recency'` và chạy từ cell cấu hình trở đi hoặc dùng
session mới. Tải `debug_30m_recency_seed42.zip` để so sánh. Hai lần giữ nguyên model,
history 200, LR và seed. History chứa SHA-256 của tập row_id/target validation.

Theo dõi `train_probe_auc`,
`val_auc`, `val_loss`, `val_mean_prediction` và `val_positive_rate`. Nếu train probe
tiếp tục tăng nhưng val giảm, early stopping sẽ giữ checkpoint AUC cao nhất.
Tăng số epoch chỉ giúp khi validation còn cải thiện.

Để so sánh: chạy `compare_runs.py` với đường dẫn các thư mục run.
Nếu muốn đo lại mốc 15M, chọn `v5_regularized` trong cùng notebook.
Checkpoint v5 không tương thích trực tiếp với checkpoint v4. Notebook này phục vụ
huấn luyện offline; suy luận online theo API Kaggle cần phần triển khai riêng.
''')])
    for i, cell in enumerate(notebook['cells']):
        cell['id'] = f'saint-v5-{i:02d}'
    notebook_path = ROOT / 'kaggle_saint_plus_v5.ipynb'
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
    with ZipFile(ROOT / 'saint_plus_v5_kaggle.zip', 'w', ZIP_DEFLATED) as archive:
        archive.write(notebook_path, notebook_path.name)
        for name in SOURCES:
            archive.write(ROOT / name, name)
        archive.write(ROOT / 'KAGGLE_V5.md', 'KAGGLE_V5.md')
    print('Built:', notebook_path.name, 'and saint_plus_v5_kaggle.zip')


if __name__ == '__main__':
    main()
