"""Fit a pressure-only LSTM to a complete free-space recording."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import causal_indices, dump_json, fit_standardizer, sha256
from .free_motion import FreeMotionLSTM
from .pressure_memory import FEATURES, PressureMemory


TARGETS = ['Vout2_V', 'Vout3_V', 'tip_bending_y_deg']
KIND = 'pressure_only_free_motion_bending_lstm'
RATE = 20
TICK_NS = 1_000_000_000 // RATE
LENGTH = 4 * RATE + 1
WINDOW_SECONDS = (2, 4)
SUPPORTED_LENGTHS = tuple(seconds * RATE + 1 for seconds in WINDOW_SECONDS)
STRIDE = 5
MAX_AGE_NS = 100_000_000
SPLITS = ['train', 'validation', 'test']


class FreeBendingModel:
    """Use pressure features in checkpoint order and return V, V, degrees."""

    def __init__(self, path):
        self.checkpoint = torch.load(path, weights_only=True, map_location='cpu')
        c = self.checkpoint
        if ((c['kind'], c['feature_order'], c['targets'], c['sample_rate_hz'])
                != (KIND, FEATURES, TARGETS, RATE) or c['sequence_length'] not in SUPPORTED_LENGTHS):
            raise ValueError('Expected three-output free-space checkpoint')
        self.model = FreeMotionLSTM(c['hidden_size'], len(TARGETS))
        self.model.load_state_dict(c['state_dict'])
        self.model.eval()
        self.mean, self.scale, self.target_scale, self.anchor, self.baseline = [
            np.asarray(c[key], dtype=np.float32) for key in
            ('input_mean', 'input_scale', 'target_scale', 'zero_anchor_normalized', 'baseline')
        ]

    @torch.inference_mode()
    def predict(self, windows, baseline=None):
        """Use the training baseline by default, or a measured unloaded V/V/° reference."""
        windows = np.asarray(windows, dtype=np.float32)
        reference = self.baseline if baseline is None else np.asarray(baseline, dtype=np.float32)
        if (windows.ndim != 3 or windows.shape[1:] != (self.checkpoint['sequence_length'], len(FEATURES))
                or not np.isfinite(windows).all() or reference.shape != (len(TARGETS),)
                or not np.isfinite(reference).all()):
            raise ValueError('Expected finite pressure windows and three reference values')
        if not len(windows):
            return np.empty((0, len(TARGETS)), dtype=np.float32)
        out = []
        for start in range(0, len(windows), 256):
            batch = torch.from_numpy((windows[start:start+256] - self.mean) / self.scale)
            out.append((self.model(batch).numpy() - self.anchor) * self.target_scale + reference)
        return np.concatenate(out)


def read_pressure_holds(run, hold_count):
    commands = pd.read_csv(run/'commands.csv')
    writes = commands[commands.write_status.isin(['sent_unverified', 'echo_verified'])]
    changes = writes[writes.reason == 'command']
    steps = changes.host_monotonic_ns.to_numpy(np.int64)
    pressure = changes.pressure_command_bar.to_numpy()
    holds = np.diff(steps) / 1e9
    if (len(steps) != hold_count + 1 or pressure[0] <= 0 or pressure[-1] != 0
            or (pressure[:-1] == 0).sum() != hold_count // 20 or not np.allclose(holds, 5., atol=.15)
            or not np.all(np.diff(pressure) != 0)
            or not np.all((pressure >= 0) & (pressure <= 1.5))
            or set(commands.reason) - {'command', 'startup', 'shutdown', 'refresh', 'heartbeat'}
            or commands.write_status.str.startswith('failed').any()):
        raise ValueError(f'Expected {hold_count} uninterrupted five-second holds and a final return to zero')
    return steps, pressure


def planned_free_space_holds(notes):
    hold_count = notes.get('planned_pressure_protocol', {}).get('commands', 400)
    if type(hold_count) is not int or hold_count < 100 or hold_count % 100:
        raise ValueError('Expected a planned number of complete 100-hold blocks')
    return hold_count


def read_combined_targets(run):
    columns = [*TARGETS, 'host_monotonic_ns', 'pressure_command_bar', 'bendlabs_sample_monotonic_ns',
               'bendlabs_valid', 'sensor_dry_run', 'bendlabs_dry_run', 'bendlabs_source_run',
               'bendlabs_connection_generation']
    samples = pd.read_csv(run/'combined.csv', usecols=columns)
    native_ns = samples.host_monotonic_ns.to_numpy(np.int64)
    if not np.all(np.diff(native_ns) > 0) or samples.sensor_dry_run.ne(False).any():
        raise ValueError('Expected chronological real Wheatstone samples')
    targets = samples[TARGETS].to_numpy(np.float32)
    # Use the last causal joined sample and check the full age of the angle again.
    # Retain invalid rows in the timeline so we cannot bridge a flagged gap.
    angle_ns = samples.bendlabs_sample_monotonic_ns.fillna(-1).to_numpy(np.int64)
    valid_native = (samples.bendlabs_valid.eq(True) & samples.bendlabs_dry_run.eq(False)).to_numpy()
    valid_native &= ((angle_ns > 0) & (angle_ns <= native_ns)
                     & (native_ns-angle_ns <= MAX_AGE_NS) & np.isfinite(targets).all(1))
    if (samples.loc[valid_native, 'bendlabs_source_run'].nunique() != 1
            or samples.loc[valid_native, 'bendlabs_connection_generation'].nunique() != 1):
        raise ValueError('Expected a single uninterrupted Bend Labs connection')
    return samples, native_ns, targets, angle_ns, valid_native


def load_dataset(run, length=LENGTH):
    files = ['manifest.json', 'commands.csv', 'combined.csv']
    hashes = {name: sha256(run/name) for name in files}
    manifest = json.loads((run/files[0]).read_text())
    settings = manifest['settings']
    notes = json.loads(settings['notes'])
    if (manifest['status'] != 'closed' or manifest.get('error') or settings['dry_run']
            or notes['condition'] != 'no_obstacle' or notes['obstacle_present'] is not False
            or notes['target_columns'] != TARGETS):
        raise ValueError('Expected a closed real no-obstacle recording with all three targets')
    hold_count = planned_free_space_holds(notes)
    steps, pressure = read_pressure_holds(run, hold_count)
    holds = np.diff(steps) / 1e9
    samples, native_ns, targets, angle_ns, valid_native = read_combined_targets(run)
    initial = ((native_ns >= steps[0]-5_000_000_000) & (native_ns < steps[0])
               & (samples.pressure_command_bar.to_numpy() == 0) & valid_native)
    if initial.sum() < 100:
        raise ValueError('Missing the initial unloaded reference window')
    baseline = np.median(targets[initial], axis=0)
    grid = np.arange(steps[0]-5_000_000_000, steps[-1], TICK_NS, dtype=np.int64)
    grid_pressure = np.r_[0., pressure][np.searchsorted(steps, grid, side='right')]
    memory = PressureMemory()
    features = np.stack([memory.step(t, p) for t, p in zip(grid, grid_pressure)])
    source, fresh = causal_indices(native_ns, grid, MAX_AGE_NS)
    source = np.maximum(source, 0)
    fresh &= valid_native[source] & (grid-angle_ns[source] <= MAX_AGE_NS)
    table_parts, windows, output = [], [], []
    hold_boundaries = [0, hold_count * 3 // 5, hold_count * 4 // 5, hold_count]
    boundaries = steps[hold_boundaries]
    for split, begin, end in zip(SPLITS, boundaries[:-1], boundaries[1:]):
        lo, hi = np.searchsorted(grid, [begin, end])
        starts = np.arange(lo, hi-length+1, STRIDE)
        indices = starts[:, None] + np.arange(length)
        split_valid = fresh & (native_ns[source] >= begin) & (angle_ns[source] >= begin)
        indices = indices[split_valid[indices].all(1)]
        if len(indices) == 0:
            raise ValueError(f'No valid windows for {split}')
        last = indices[:, -1]
        table_parts.append(pd.DataFrame({
            'split': split, 'window_start_monotonic_ns': grid[indices[:, 0]],
            'window_end_monotonic_ns': grid[last],
            'time_s_from_step_1': (grid[last]-steps[0])/1e9,
            'hold': np.searchsorted(steps, grid[last], side='right'),
            'pressure_command_bar': grid_pressure[last],
            'voltage_sample_monotonic_ns': native_ns[source[last]],
            'bend_sample_monotonic_ns': angle_ns[source[last]],
        }))
        windows.append(features[indices])
        output.append(targets[source[last]])
    audit = dict(run=run.name, source_path=str(run.resolve()), sha256=hashes, holds=hold_count,
                 hold_durations_s=dict(min=float(holds.min()), max=float(holds.max())),
                 split_holds=dict(zip(SPLITS, np.diff(hold_boundaries).tolist())),
                 split_bounds_monotonic_ns=boundaries.tolist(), combined_rows=len(samples),
                 fresh_native_rows=int(valid_native.sum()), fresh_grid_rows=int(fresh.sum()),
                 grid_rows=len(grid), max_target_age_ms=MAX_AGE_NS/1e6,
                 baseline=baseline.tolist(), baseline_rows=int(initial.sum()),
                 feature_order=FEATURES, targets=TARGETS, sample_rate_hz=RATE,
                 window_seconds=(length-1)/RATE, sequence_length=length, stride_seconds=STRIDE/RATE,
                 alignment='Latest causal combined row. Both source timestamps must fall within the split.',
                 fit_scope='Initial unloaded reference and chronological training block. Validation selects epoch.')
    return np.concatenate(windows), np.concatenate(output), pd.concat(table_parts, ignore_index=True), audit


def fit(run, output, epochs, window_seconds=4):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    length = window_seconds * RATE + 1
    x, measured, table, audit = load_dataset(run, length)
    output.mkdir(parents=True, exist_ok=False)
    split = {s: np.flatnonzero(table.split == s) for s in SPLITS}
    train, val = split['train'], split['validation']
    print('Windows:', {k: len(v) for k, v in split.items()}, flush=True)
    baseline = np.asarray(audit['baseline'], dtype=np.float32)
    y = measured - baseline
    mean, scale = fit_standardizer(x[train])
    target_scale = np.maximum(y[train].std(0), 1e-6)
    nx = torch.from_numpy((x-mean)/scale)
    ny = torch.from_numpy(y/target_scale)
    rest = torch.from_numpy(np.broadcast_to(-mean/scale, (1, length, len(FEATURES))).copy())
    model = FreeMotionLSTM(outputs=len(TARGETS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    loader = DataLoader(TensorDataset(nx[train], ny[train]), batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(42))
    best_loss, best_state, best_epoch = float('inf'), None, 0
    history = []
    for epoch in range(1, epochs+1):
        model.train()
        losses = []
        for batch, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(batch)-model(rest), target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            anchor = model(rest)
            validation = torch.cat([model(batch)-anchor for batch in nx[val].split(256)])
            score = float(nn.functional.mse_loss(validation, ny[val]))
        if not np.isfinite(score):
            raise ValueError('Nonfinite validation loss')
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), validation_loss=score))
        if score < best_loss-1e-6:
            best_loss, best_epoch = score, epoch
            best_state = {name: layer.detach().clone() for name, layer in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0:
            print(f'Epoch {epoch:2d} validation MSE {score:.5f} (best {best_epoch})', flush=True)
        if epoch-best_epoch >= 12:
            break
    model.load_state_dict(best_state)
    with torch.inference_mode():
        anchor = model(rest).numpy()[0]
    checkpoint = dict(schema_version=1, kind=KIND, feature_order=FEATURES, targets=TARGETS,
                      hidden_size=model.lstm.hidden_size, state_dict=best_state, source_run=run.name,
                      sequence_length=length, sample_rate_hz=RATE, window_seconds=window_seconds,
                      input_mean=mean.tolist(), input_scale=scale.tolist(), target_scale=target_scale.tolist(),
                      zero_anchor_normalized=anchor.tolist(), baseline=baseline.tolist(), best_epoch=best_epoch)
    torch.save(checkpoint, output/'model.pt')
    saved = FreeBendingModel(output/'model.pt')
    predicted = saved.predict(x)
    np.testing.assert_allclose(saved.predict(np.zeros((1, length, len(FEATURES))))[0],
                               baseline, rtol=0, atol=1e-5)
    residual = measured-predicted
    design = np.vander(table.pressure_command_bar.to_numpy(), 4, increasing=True)
    cubic = design @ np.linalg.lstsq(design[train], measured[train], rcond=None)[0]
    metrics = dict(best_epoch=best_epoch, epochs_run=len(history), targets=TARGETS)
    for name, ix in split.items():
        metrics[name] = dict(windows=len(ix), MAE=np.abs(residual[ix]).mean(0).tolist(),
                             RMSE=np.sqrt(np.mean(residual[ix]**2, axis=0)).tolist())
    test = split['test']
    metrics['instant_pressure_cubic_test_RMSE'] = np.sqrt(np.mean((measured[test]-cubic[test])**2, 0)).tolist()
    for j, name in enumerate(TARGETS):
        table[f'measured_{name}'] = measured[:, j]
        table[f'predicted_{name}'] = predicted[:, j]
    for name, digest in audit['sha256'].items():
        if sha256(run/name) != digest:
            raise ValueError(f'Recording changed during training: {name}')
    dump_json(output/'dataset_manifest.json', audit)
    dump_json(output/'metrics.json', metrics)
    pd.DataFrame(history).to_csv(output/'history.csv', index=False)
    table.to_csv(output/'predictions.csv', index=False)
    plot_test(table.iloc[test], output/'heldout_predictions.png')
    print(json.dumps(metrics, indent=2), flush=True)


def plot_test(test, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True, layout='constrained')
    fig.suptitle('Free-space LSTM · final 80 pressure holds')
    time_s = test.time_s_from_step_1
    axes[0].step(time_s, test.pressure_command_bar, where='post', color='#475569')
    axes[0].set_ylabel('Command (bar)')
    for ax, target, title in zip(axes[1:], TARGETS, ['Vout2 (V)', 'Vout3 (V)', 'Bend Labs Y (°)']):
        ax.plot(time_s, test[f'measured_{target}'], color='#2563eb', label='Measured')
        ax.plot(time_s, test[f'predicted_{target}'], '--', color='#c2410c', label='Predicted')
        ax.set_ylabel(title)
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=.25)
    axes[-1].set_xlabel('Seconds since first pressure hold')
    fig.savefig(path, dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Path to the closed free-space recording')
    parser.add_argument('--output', type=Path, required=True, help='New checkpoint directory')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--window-seconds', type=int, choices=WINDOW_SECONDS, default=4)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    fit(args.run, args.output, args.epochs, args.window_seconds)
