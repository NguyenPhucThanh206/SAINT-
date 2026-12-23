"""Shared environment defaults for local runs and Kaggle notebooks."""
import os
from pathlib import Path


def on_kaggle():
    return Path('/kaggle/working').is_dir() and Path('/kaggle/input').is_dir()


def env_flag(name, default=True):
    value = os.environ.get(name, '1' if default else '0').lower()
    if value not in {'0', '1', 'false', 'true'}:
        raise ValueError(f'{name} must be 0 or 1')
    return value in {'1', 'true'}


def work_root():
    return Path('/kaggle/working') if on_kaggle() else Path('.')


def data_directory():
    if os.environ.get('RIIID_DIR'):
        return Path(os.environ['RIIID_DIR'])
    if not on_kaggle():
        return Path('.')
    root = Path('/kaggle/input')
    candidates = [root / 'riiid-test-answer-prediction',
                  root / 'competitions' / 'riiid-test-answer-prediction']
    for path in candidates:
        if (path / 'train.csv').is_file() and (path / 'questions.csv').is_file():
            return path
    matches = [p.parent for p in root.rglob('questions.csv') if (p.parent / 'train.csv').is_file()]
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError('Set RIIID_DIR to the folder containing train.csv and questions.csv')


def prepared_directory():
    return Path(os.environ.get('RIIID_DATA', os.environ.get('RIIID_OUT', str(work_root() / 'artifacts/v5'))))


def run_directory():
    return Path(os.environ.get('RIIID_RUN_OUT', str(work_root() / 'runs' / os.environ.get('RIIID_RUN', 'v5'))))
