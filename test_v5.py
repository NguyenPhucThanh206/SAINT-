"""Causal features, window coverage, train-only fitting, and model perturbations."""
import unittest
import os
import tempfile
import pickle
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from features import NUM_EXERCISES, prepare_base, build
from features_v5 import build_new
from features_recency_v5 import build_recency
from holdout_v5 import create_holdout, read_with_holdout
from model_v5 import SAINTPlus, V4Baseline
from model_v4 import SAINTPlus as OriginalV4
from preprocess_v5 import static_features, validation_mask, window_plan, write_windows, parse_args as preprocess_args
from dataset_v5 import RiiidDataset
from train_v5 import parse_args as training_args, learning_rate_factor


def fixture():
    rows = []
    # Repeated questions/tags inside bundles exercise the update boundary.
    for user in range(6):
        for bundle in range(8):
            for j in range(1 + bundle % 3):
                rows.append(dict(row_id=len(rows), user_id=user, timestamp=bundle * 60000,
                                 content_id=(bundle + j) % 5, content_type_id=0,
                                 user_answer=(bundle + j + user) % 4,
                                 answered_correctly=(bundle + j + user) % 2,
                                 prior_question_elapsed_time=np.nan if bundle == 0 else 20000.,
                                 prior_question_had_explanation=None if bundle == 0 else bundle % 2 == 0))
    raw = pd.DataFrame(rows)
    raw['prior_question_had_explanation'] = raw['prior_question_had_explanation'].astype('boolean')
    df, _ = prepare_base(raw)
    questions = pd.DataFrame(dict(question_id=np.arange(5), part=[1, 1, 2, 2, 3]))
    tags = np.zeros((NUM_EXERCISES, 6), np.int64)
    tags[1:6] = [[1, 2, 0, 0, 0, 0], [2, 1, 0, 0, 0, 0],
                 [2, 3, 3, 0, 0, 0], [3, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]]
    F, stats = build(df, train_mask=np.ones(len(df), bool), questions=questions)
    return df, F, stats, tags


class PipelineTests(unittest.TestCase):
    def test_frozen_holdout_keeps_targets_when_training_expands(self):
        df, _, _, _ = fixture()
        df = pd.concat([df.groupby('user_id').head(7), df.groupby('user_id').tail(8)], ignore_index=True)
        df['row_id'] = np.arange(len(df))
        df['content_type_id'] = 0
        anchor_rows = 42
        dtypes = dict(row_id='int64', user_id='int32', content_type_id='int8', answered_correctly='int8')
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            csv = directory / 'train.csv'
            df.to_csv(csv, index=False)
            path = directory / 'holdout.npz'
            holdout, metadata = create_holdout(csv, path, anchor_rows, .4, 42)
            anchor, _ = read_with_holdout(csv, dtypes, anchor_rows, anchor_rows, holdout)
            expanded, excluded = read_with_holdout(csv, dtypes, len(df), anchor_rows, holdout)
            select = lambda frame: frame.loc[frame.user_id.isin(holdout['user_id']), 'row_id'].to_numpy()
            np.testing.assert_array_equal(select(anchor), select(expanded))
            self.assertGreater(len(expanded), len(anchor))
            self.assertGreater(excluded, 0)
            self.assertTrue((~expanded.loc[expanded.row_id >= anchor_rows, 'user_id'].isin(holdout['user_id'])).all())
            saved, saved_metadata = create_holdout(csv, path, anchor_rows, .4, 42)
            self.assertEqual(metadata, saved_metadata)
            np.testing.assert_array_equal(saved['row_id'], holdout['row_id'])
            self.assertEqual(excluded, len(df) - len(expanded))
            changed = df.copy()
            changed.loc[changed.row_id == holdout['row_id'][0], 'answered_correctly'] ^= 1
            changed.to_csv(csv, index=False)
            with self.assertRaisesRegex(ValueError, 'differ'):
                read_with_holdout(csv, dtypes, len(df), anchor_rows, holdout)

    def test_recency_matches_independent_bundle_history(self):
        df, _, stats, tags = fixture()
        # Longer histories exercise rolling windows that have already reached ten observations.
        repetitions = []
        for repeat in range(3):
            frame = df.copy()
            frame['timestamp'] += repeat * 600000
            repetitions.append(frame)
        df = pd.concat(repetitions, ignore_index=True)
        df['row_id'] = np.arange(len(df))
        df['content_type_id'] = 0
        df, _ = prepare_base(df)
        F, _ = build(df, stats=stats)
        prior = float(stats['prior'])
        actual = build_recency(F, tags, prior, block_rows=1)
        for user in np.unique(F['user']):
            questions, parts, tag_history = {}, {}, {}
            streak = 0
            for bid in np.unique(F['bid'][F['user'] == user]):
                rows = np.flatnonzero(F['bid'] == bid)
                for row in rows:
                    now = F['ts'][row]
                    q = questions.get(F['ex_id'][row], [])
                    part = parts.get(F['part'][row], [])
                    row_tags = set(tags[F['ex_id'][row]]) - {0}
                    age = lambda history: np.log1p(min(max((now - history[-1][0]) / 1000, 0), 365 * 86400)) / 18 if history else 0
                    accuracy = lambda history: (sum(y for _, y in history[-10:]) + 2 * prior) / (min(len(history), 10) + 2)
                    log_count = lambda history: np.log1p(min(len(history), 10)) / np.log(11)
                    tag_rows = [tag_history.get(tag, []) for tag in row_tags]
                    expected = [age(q), bool(q), q[-1][1] if q else prior,
                                age(part), accuracy(part), log_count(part),
                                np.mean([age(h) for h in tag_rows]) if tag_rows else 0,
                                min([age(h) for h in tag_rows]) if tag_rows else 0,
                                np.mean([accuracy(h) for h in tag_rows]) if tag_rows else prior,
                                min([accuracy(h) for h in tag_rows]) if tag_rows else prior,
                                np.mean([log_count(h) for h in tag_rows]) if tag_rows else 0,
                                np.log1p(min(streak, 50)) / np.log(51)]
                    np.testing.assert_allclose(actual[row], expected, atol=1e-6)
                for row in rows:
                    value = (F['ts'][row], int(F['y'][row]))
                    questions.setdefault(F['ex_id'][row], []).append(value)
                    parts.setdefault(F['part'][row], []).append(value)
                    for tag in set(tags[F['ex_id'][row]]) - {0}:
                        tag_history.setdefault(tag, []).append(value)
                    streak = 0 if F['y'][row] else streak + 1
        np.testing.assert_allclose(actual, build_recency(F, tags, prior), atol=1e-7)
        changed = {key: value.copy() for key, value in F.items()}
        cut = F['first_idx'][4]
        changed['y'][cut:] = 1 - changed['y'][cut:]
        updated = build_recency(changed, tags, prior)
        safe = F['bid'] <= F['bid'][cut]
        np.testing.assert_array_equal(actual[safe], updated[safe])
        self.assertGreater(np.abs(actual[~safe] - updated[~safe]).max(), 0)

    def test_kaggle_environment_and_cli_override(self):
        environment = dict(RIIID_DIR='/kaggle/input/riiid', RIIID_OUT='/kaggle/working/data',
                           RIIID_RUN_OUT='/kaggle/working/runs/test', RIIID_NROWS='1234',
                           RIIID_MAXLEN='48', RIIID_TARGETLEN='24', RIIID_BATCH='16',
                           RIIID_EPOCHS='2', RIIID_LSTM='0', RIIID_AMP='0', RIIID_STORAGE='npy')
        with patch.dict(os.environ, environment, clear=True):
            prep = preprocess_args([])
            train = training_args([])
            self.assertEqual(prep.data_dir, Path('/kaggle/input/riiid'))
            self.assertEqual(prep.nrows, 1234)
            self.assertEqual(prep.storage, 'npy')
            self.assertEqual(train.data, prep.out)
            self.assertEqual(train.batch_size, 16)
            self.assertTrue(train.no_lstm)
            self.assertTrue(train.no_amp)
            self.assertEqual(training_args(['--batch-size', '8']).batch_size, 8)

    def test_memory_mapped_and_npz_datasets_match(self):
        df, F, _, _ = fixture()
        val = validation_mask(F)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_windows(directory, F, df, val, 12, 5, storage='npy')
            write_windows(directory, F, df, val, 12, 5, storage='npz')
            for split in ('train', 'val'):
                mapped = RiiidDataset(directory / f'{split}_v5', num_features=5)
                compressed = RiiidDataset(directory / f'{split}_v5.npz', num_features=5)
                self.assertIsInstance(mapped.data['rolling_features'], np.memmap)
                self.assertEqual(len(mapped), len(compressed))
                for i in range(len(mapped)):
                    for key in mapped.data:
                        torch.testing.assert_close(mapped[i][key], compressed[i][key])
                self.assertEqual(mapped[0]['rolling_features'].shape[-1], 5)
                reopened = pickle.loads(pickle.dumps(mapped))
                self.assertIsInstance(reopened.data['rolling_features'], np.memmap)
                torch.testing.assert_close(reopened[0]['target'], mapped[0]['target'])
                reopened.close()
                mapped.close()
                compressed.close()

    def test_features_against_independent_history(self):
        df, F, stats, tags = fixture()
        prior = float(stats['prior'])
        actual = build_new(df, F, tags, prior)
        np.testing.assert_allclose(actual, build_new(df, F, tags, prior, block_rows=1), atol=1e-7)
        for user in np.unique(F['user']):
            tag_history, answers = {}, np.ones(4)
            for bid in np.unique(F['bid'][F['user'] == user]):
                rows = np.flatnonzero(F['bid'] == bid)
                for row in rows:
                    row_tags = set(tags[F['ex_id'][row]]) - {0}
                    counts = [tag_history.get(tag, (0, 0))[0] for tag in row_tags]
                    accuracy = [(tag_history.get(tag, (0, 0))[1] + 5 * prior) /
                                (tag_history.get(tag, (0, 0))[0] + 5) for tag in row_tags]
                    expected = [np.mean(accuracy) if accuracy else prior,
                                min(accuracy) if accuracy else prior,
                                np.mean(np.log1p(counts)) / 6 if counts else 0,
                                np.mean(np.array(counts) == 0) if counts else 1,
                                np.std(accuracy) if accuracy else 0]
                    np.testing.assert_allclose(actual[row, :5], expected, atol=1e-6)
                    np.testing.assert_allclose(actual[row, 5:9], answers / answers.sum(), atol=1e-7)
                for row in rows:
                    for tag in set(tags[F['ex_id'][row]]) - {0}:
                        count, correct = tag_history.get(tag, (0, 0))
                        tag_history[tag] = count + 1, correct + F['y'][row]
                    answers[df['user_answer'].iloc[row]] += 1
        no_tags = build_new(df, F, np.zeros_like(tags), prior)
        self.assertTrue(np.isfinite(no_tags).all())

    def test_no_current_or_future_bundle_features(self):
        df, F, stats, tags = fixture()
        baseline = build_new(df, F, tags, float(stats['prior']))
        cut = F['first_idx'][4]
        changed = df.copy()
        changed.loc[cut:, 'answered_correctly'] = 1 - changed.loc[cut:, 'answered_correctly']
        changed.loc[cut:, 'user_answer'] = (changed.loc[cut:, 'user_answer'] + 1) % 4
        updated, _ = build(changed, stats=stats)
        new = build_new(changed, updated, tags, float(stats['prior']))
        safe = F['bid'] <= F['bid'][cut]
        np.testing.assert_array_equal(baseline[safe], new[safe])
        self.assertGreater(np.abs(baseline[~safe] - new[~safe]).max(), 0)

    def test_splits_windows_and_training_statistics(self):
        _, F, _, _ = fixture()
        val = validation_mask(F)
        for start in F['first_idx']:
            rows = F['bid'] == F['bid'][start]
            self.assertEqual(len(np.unique(val[rows])), 1)
        coverage = np.zeros(len(val), int)
        for context, start, end, is_val in window_plan(F, val, 12, 5):
            coverage[start:end] += 1
            self.assertLessEqual(end - context, 12)
            self.assertEqual(F['user'][context], F['user'][end - 1])
            self.assertTrue((val[start:end] == is_val).all())
            if not is_val:
                self.assertFalse(val[context:end].any())
        np.testing.assert_array_equal(coverage, np.ones(len(val)))
        baseline = static_features(F, ~val, 42)
        changed = {key: value.copy() for key, value in F.items()}
        changed['y'][val] = 1 - changed['y'][val]
        changed['elapsed'][val] = 0.99
        perturbed = static_features(changed, ~val, 42)
        for before, after in zip(baseline[:3], perturbed[:3]):
            np.testing.assert_array_equal(before, after)
        # Flip every label of one train user: their own OOF item features stay fixed.
        user_rows = (F['user'] == F['user'][0]) & ~val
        changed = {key: value.copy() for key, value in F.items()}
        changed['y'][user_rows] = 1 - changed['y'][user_rows]
        perturbed = static_features(changed, ~val, 42)
        np.testing.assert_array_equal(baseline[0][user_rows], perturbed[0][user_rows])

    def test_v4_window_layout_matches_original_chunking(self):
        df, F, _, _ = fixture()
        val = validation_mask(F, mode='user')
        max_len = 7
        plan = window_plan(F, val, max_len, 5, mode='v4')
        slot = F['cnt'] % max_len
        chunk = np.cumsum(slot == 0) - 1
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_windows(directory, F, df, val, max_len, 5, window_mode='v4')
            for name, flag in [('train', False), ('val', True)]:
                expected_ids = np.full((sum(p[3] == flag for p in plan), max_len), -1, np.int64)
                expected_start = np.zeros_like(expected_ids)
                i = 0
                for chunk_id in np.unique(chunk):
                    rows = np.flatnonzero(chunk == chunk_id)
                    if val[rows[0]] != flag:
                        continue
                    expected_ids[i, slot[rows]] = F['row_id'][rows]
                    chunk_start = F['cnt'][rows[0]]
                    expected_start[i, slot[rows]] = np.maximum(F['cnt_b'][rows] - chunk_start, 0)
                    i += 1
                with np.load(directory / f'{name}_v5.npz') as data:
                    np.testing.assert_array_equal(data['row_id'], expected_ids)
                    np.testing.assert_array_equal(data['nn_bundle_start'], expected_start)
                    np.testing.assert_array_equal(data['loss_mask'], expected_ids >= 0)

    def test_warmup_uses_optimizer_steps(self):
        self.assertAlmostEqual(learning_rate_factor(0, 10000, 1000, .02), .001)
        self.assertAlmostEqual(learning_rate_factor(1000, 10000, 1000, .02), 1)
        self.assertAlmostEqual(learning_rate_factor(10000, 10000, 1000, .02), .02)
        self.assertAlmostEqual(learning_rate_factor(0, 10000, 0, .02), 1)


class ModelTests(unittest.TestCase):
    def test_v4_control_reuses_original_forward(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        tags = torch.zeros(NUM_EXERCISES, 6, dtype=torch.long)
        original = OriginalV4(tags, 11, d_model=16, num_heads=4, num_layers=1, dropout=0).eval()
        control = V4Baseline(tags, 11, d_model=16, num_heads=4, num_layers=1, dropout=0).eval()
        control.load_state_dict(original.state_dict())
        df, F, _, _ = fixture()
        val = validation_mask(F, mode='user')
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_windows(directory, F, df, val, 7, 5, window_mode='v4')
            dataset = RiiidDataset(directory / 'val_v5.npz')
            batch = {key: value.unsqueeze(0) for key, value in dataset[0].items()}
            expected = original(batch['nn_content_id'], batch['nn_correctness'], batch['nn_elapsed'],
                                batch['nn_lag_time'], batch['nn_part'], batch['nn_had_explanation'],
                                batch['difficulty'], batch['user_acc'], batch['nn_time_min'],
                                batch['rolling_features'], batch['nn_bundle_start'])
            torch.testing.assert_close(control(batch), expected, rtol=0, atol=0)

    def test_accumulation_weights_targets_equally(self):
        torch.manual_seed(42)
        model = torch.nn.Linear(3, 1)
        inputs = torch.randn(7, 3)
        target = torch.rand(7, 1)
        torch.nn.functional.binary_cross_entropy_with_logits(model(inputs), target).backward()
        expected = [parameter.grad.clone() for parameter in model.parameters()]
        model.zero_grad(set_to_none=True)
        normalizer = 10
        for selection in (slice(0, 2), slice(2, 7)):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(inputs[selection]), target[selection], reduction='sum')
            (loss / normalizer).backward()
        for parameter, reference in zip(model.parameters(), expected):
            parameter.grad.mul_(normalizer / len(target))
            torch.testing.assert_close(parameter.grad, reference, atol=1e-7, rtol=1e-6)

    def test_bundle_causality_and_backward_for_ablations(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        batch_size, length, features = 2, 12, 31
        tags = torch.zeros(NUM_EXERCISES, 6, dtype=torch.long)
        data = dict(nn_content_id=torch.randint(1, 15, (batch_size, length)),
                    nn_correctness=torch.randint(0, 2, (batch_size, length)),
                    nn_elapsed=torch.rand(batch_size, length), nn_lag_time=torch.rand(batch_size, length),
                    nn_part=torch.randint(1, 8, (batch_size, length)),
                    nn_had_explanation=torch.randint(1, 3, (batch_size, length)),
                    nn_user_answer=torch.randint(2, 6, (batch_size, length)),
                    difficulty=torch.rand(batch_size, length), user_acc=torch.rand(batch_size, length),
                    nn_time_min=(torch.arange(length) // 3).float().repeat(batch_size, 1),
                    rolling_features=torch.rand(batch_size, length, features),
                    nn_bundle_start=(torch.arange(length) // 3 * 3).repeat(batch_size, 1))
        # A padded example must remain finite and must not affect the other sample.
        data['nn_content_id'][1, 9:] = 0
        for lstm, time, answer, rolling in [(True, True, True, True), (False, False, False, False)]:
            model = SAINTPlus(tags, features, d_model=16, num_heads=4, num_layers=1,
                              dropout=0, use_lstm=lstm, use_time_attn=time,
                              use_answer=answer, use_rolling=rolling).eval()
            original = model(data)
            changed = {key: value.clone() for key, value in data.items()}
            changed['nn_correctness'][:, 3:] = 1 - changed['nn_correctness'][:, 3:]
            changed['nn_user_answer'][:, 3:] = 2 + (changed['nn_user_answer'][:, 3:] - 1) % 4
            changed['nn_elapsed'][:, 3:] = torch.rand(batch_size, length - 3)
            changed['nn_had_explanation'][:, 3:] = 3 - changed['nn_had_explanation'][:, 3:]
            perturbed = model(changed)
            torch.testing.assert_close(original[:, :6], perturbed[:, :6], atol=1e-6, rtol=0)
            self.assertGreater((original[:, 6:] - perturbed[:, 6:]).abs().max().item(), 1e-7)
            self.assertTrue(torch.isfinite(original).all())
            original[:, :9].sum().backward()
            for parameter in model.parameters():
                if parameter.grad is not None:
                    self.assertTrue(torch.isfinite(parameter.grad).all())


if __name__ == '__main__':
    unittest.main()
