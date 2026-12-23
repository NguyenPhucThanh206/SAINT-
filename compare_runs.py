"""Compare run histories; verify identical rows and targets before blending."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


def load_predictions(directory):
    with np.load(directory / 'val_predictions.npz', allow_pickle=False) as archive:
        order = np.argsort(archive['row_id'])
        rows, y, pred = [archive[key][order] for key in ('row_id', 'target', 'prediction')]
    if len(np.unique(rows)) != len(rows):
        raise ValueError(f'Duplicate row IDs in {directory}')
    return rows, y, pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--blend-out', type=Path)
    args = parser.parse_args()
    predictions = []
    rows = y = None
    signature = None
    for run in args.runs:
        history = json.loads((run / 'history.json').read_text(encoding='utf-8'))
        current_rows, current_y, pred = load_predictions(run)
        if rows is None:
            rows, y = current_rows, current_y
            signature = history['validation_signature']
        elif (signature != history['validation_signature'] or
              not np.array_equal(rows, current_rows) or not np.array_equal(y, current_y)):
            raise ValueError('Runs use different validation targets; compare on a shared holdout')
        print(f'{run}: AUC={roc_auc_score(y, pred):.6f}, logloss={log_loss(y, pred):.6f}, n={len(y)}')
        predictions.append(pred)
    if len(predictions) > 1:
        blend = np.mean(predictions, axis=0)
        print(f'Equal-weight blend: AUC={roc_auc_score(y, blend):.6f}, logloss={log_loss(y, blend):.6f}')
        if args.blend_out:
            args.blend_out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.blend_out, row_id=rows, target=y, prediction=blend)


if __name__ == '__main__':
    main()
