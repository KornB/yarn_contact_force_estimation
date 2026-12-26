"""Train a binary tip-contact LSTM on residual voltage and Bend Labs Y."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import causal_indices, dump_json, fit_standardizer, sha256
from .pressure_memory import PressureMemory
from .train_free_bending import (
    MAX_AGE_NS, RATE, SPLITS, STRIDE, SUPPORTED_LENGTHS, TARGETS, TICK_NS,
    FreeBendingModel, planned_free_space_holds, read_combined_targets, read_pressure_holds,
)


FEATURES = [
    'pressure_command_bar', 'Vout2_residual_V', 'Vout3_residual_V',
    'Vout2_minus_Vout3_residual_V', 'bend_y_residual_deg',
]
KIND = 'tip_contact_from_free_bending_residual_lstm'


def contact_features(pressure, measured, expected):
    """Compute physical-unit inputs in the order stored in the checkpoint."""
    v2, v3, bend = (measured - expected).T
    return np.column_stack([pressure, v2, v3, v2 - v3, bend]).astype(np.float32)


class ContactLSTM(nn.Module):
    def __init__(self, inputs, hidden_size=24):
        super().__init__()
        self.lstm = nn.LSTM(inputs, hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, x):
        return self.classifier(self.lstm(x)[0][:, -1]).squeeze(-1)


class TipContactPredictor:
    def __init__(self, checkpoint_path):
        self.checkpoint = torch.load(checkpoint_path, weights_only=True, map_location='cpu')
        c = self.checkpoint
        self.length = c['sequence_length']
        if ((c['schema_version'], c['kind'], c['feature_order'], c['sample_rate_hz'])
                != (1, KIND, FEATURES, RATE) or self.length not in SUPPORTED_LENGTHS):
            raise ValueError('Expected a supported tip-contact checkpoint with Bend Labs Y')
        self.model = ContactLSTM(len(FEATURES), c['hidden_size'])
        self.model.load_state_dict(c['state_dict'])
        self.model.eval()
        self.mean = np.asarray(c['input_mean'], dtype=np.float32)
        self.scale = np.asarray(c['input_scale'], dtype=np.float32)
        self.threshold = c['threshold']

    @torch.inference_mode()
    def predict_batch(self, windows):
        x = np.asarray(windows, dtype=np.float32)
        if x.ndim != 3 or x.shape[1:] != (self.length, len(FEATURES)) or not np.isfinite(x).all():
            raise ValueError(f'Expected finite {self.length} x {len(FEATURES)} residual windows')
        return probabilities(self.model, torch.from_numpy((x - self.mean) / self.scale))


def prepare_run(run, free_model, *, obstacle, along_length=False, baseline=None, contact_length=None):
    length = free_model.checkpoint['sequence_length']
    files = ['manifest.json', 'commands.csv', 'combined.csv']
    if obstacle:
        files.append('labels.json')
    hashes = {name: sha256(run / name) for name in files}
    manifest = json.loads((run / 'manifest.json').read_text())
    settings = manifest['settings']
    if manifest['status'] != 'closed' or manifest.get('error') or settings['dry_run']:
        raise ValueError(f'{run.name}: expected a closed real recording')
    position, contact_from = None, None
    if obstacle:
        label = json.loads((run / 'labels.json').read_text())
        if (label['recording_id'], label['trial_id'], label['obstacle_present'],
                label['nominal_height_mm'], label['height_reference']) != (
                run.name, settings['trial_id'], True, 31.0, 'manipulator_middle'):
            raise ValueError('Expected an operator-labelled 31 mm obstacle recording')
        if label['condition'] == 'obstacle_at_tip' and label.get('contact_at_zero_bar') is True:
            position, contact_from = 1., 0.
        elif along_length and label['condition'] == 'obstacle_along_length':
            fraction = label['position_fraction_from_base']
            contact_from = label['contact_from_bar']
            if not .5 <= fraction < 1 or not 0 < contact_from <= 1.5:
                raise ValueError('Invalid along-length placement or contact onset')
            position = 2 * fraction - 1
        else:
            raise ValueError('Unexpected condition or contact onset')
    else:
        label = json.loads(settings['notes'])
        if label.get('obstacle_present') is not False or run.name != free_model.checkpoint['source_run']:
            raise ValueError('Expected the labelled source run of the frozen free-space model')
    steps, pressures = read_pressure_holds(run, 100 if obstacle else planned_free_space_holds(label))
    _, native_ns, targets, angle_ns, valid_native = read_combined_targets(run)

    # Apply the unloaded reference for the recording session. The obstacle
    # recordings may start in contact and cannot establish their own baseline.
    baseline = free_model.baseline if baseline is None else np.asarray(baseline, dtype=np.float32)
    grid = np.arange(steps[0] - 4_000_000_000, steps[-1], TICK_NS, dtype=np.int64)
    hold = np.searchsorted(steps, grid, side='right')
    pressure = np.r_[0., pressures][hold]
    memory = PressureMemory()
    context = np.stack([memory.step(t, p) for t, p in zip(grid, pressure)])
    forward_inputs = np.lib.stride_tricks.sliding_window_view(context, length, axis=0)
    expected = free_model.predict(forward_inputs.transpose(0, 2, 1), baseline=baseline)
    grid, hold, pressure = (a[length - 1:] for a in (grid, hold, pressure))
    source, fresh = causal_indices(native_ns, grid, MAX_AGE_NS)
    source = np.maximum(source, 0)
    fresh &= valid_native[source] & (grid - angle_ns[source] <= MAX_AGE_NS)
    measured = targets[source]
    features = contact_features(pressure, measured, expected)

    # Paper experiment: vary the detector window independently of the fixed forward model.
    length = contact_length or length
    count = len(steps) - 1
    hold_contact = (pressures[:-1] >= contact_from if contact_from is not None
                    else np.zeros(count, dtype=bool))
    changes_contact = hold_contact != np.r_[False, hold_contact[:-1]]
    last_change = np.maximum.accumulate(np.where(changes_contact, steps[:-1], 0))
    split_holds = [0, 6 * count // 10, 8 * count // 10, count]
    windows, tables = [], []
    for split, first, last in zip(SPLITS, split_holds[:-1], split_holds[1:]):
        begin, end = steps[[first, last]]
        lo, hi = np.searchsorted(grid, [begin, end])
        indices = np.arange(lo, hi - length + 1, STRIDE)[:, None] + np.arange(length)
        # The classifier never shares sensor rows across chronological splits.
        # The frozen pressure model can retain earlier, causal pressure history.
        eligible = fresh & (native_ns[source] >= begin) & (angle_ns[source] >= begin)
        indices = indices[eligible[indices].all(1)]
        if along_length:
            endpoint = indices[:, -1]
            # Pressure thresholds describe the settled condition. Mask the first
            # second after crossing in either direction from the training labels.
            settled = grid[endpoint] - last_change[hold[endpoint] - 1] >= 1_000_000_000
            indices = indices[settled]
        if not len(indices):
            raise ValueError(f'{run.name}: no valid {split} windows')
        endpoint = indices[:, -1]
        windows.append(features[indices])
        table = pd.DataFrame({
            'run': run.name, 'split': split, 'contact_label': hold_contact[hold[endpoint] - 1].astype(int),
            'hold': hold[endpoint], 'time_s': (grid[endpoint] - steps[0]) / 1e9,
            'window_start_monotonic_ns': grid[indices[:, 0]],
            'window_end_monotonic_ns': grid[endpoint],
            'voltage_sample_monotonic_ns': native_ns[source[endpoint]],
            'bend_sample_monotonic_ns': angle_ns[source[endpoint]],
            **dict(zip(FEATURES, features[endpoint].T)),
        })
        if along_length:
            table['position_label'] = np.where(table.contact_label == 1, position, np.nan).astype(float)
        for i, target in enumerate(TARGETS):
            table[f'measured_{target}'] = measured[endpoint, i]
            table[f'expected_{target}'] = expected[endpoint, i]
        tables.append(table)

    audit = dict(path=str(run.resolve()), label=label, sha256=hashes, unloaded_reference=baseline.tolist(),
                 holds=count, zero_holds=int(np.count_nonzero(pressures[:-1] == 0)),
                 split_hold_bounds=split_holds, combined_rows=len(native_ns),
                 fresh_native_rows=int(valid_native.sum()),
                 min_hold_s=float(np.diff(steps).min() / 1e9),
                 max_hold_s=float(np.diff(steps).max() / 1e9))
    if along_length:
        audit.update(position_norm=position, contact_from_bar=contact_from,
                     contact_holds=int(hold_contact.sum()))
    return np.concatenate(windows), pd.concat(tables, ignore_index=True), audit


@torch.inference_mode()
def probabilities(model, x):
    model.eval()
    return np.concatenate([model(batch).sigmoid().numpy() for batch in x.split(256)])


def fit_detector(x, table, epochs):
    torch.manual_seed(42)
    train, validation = [np.flatnonzero(table.split == s) for s in SPLITS[:2]]
    mean, scale = fit_standardizer(x[train])
    normalized = torch.from_numpy((x - mean) / scale)
    y = torch.from_numpy(table.contact_label.to_numpy(np.float32))
    loader = DataLoader(TensorDataset(normalized[train], y[train]), batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(42))
    model = ContactLSTM(x.shape[2])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    positive = float(y[train].sum())
    objective = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(train)-positive)/positive))
    best_loss, best_epoch, state = float('inf'), 0, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for batch, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(batch), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            logits = torch.cat([model(batch) for batch in normalized[validation].split(256)])
            score = float(objective(logits, y[validation]))
        history.append(dict(epoch=epoch, validation_loss=score))
        if score < best_loss - 1e-6:
            best_loss, best_epoch = score, epoch
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0:
            print(f'{x.shape[2]} inputs, epoch {epoch}: validation loss {score:.4f}', flush=True)
        if epoch - best_epoch >= 10:
            break
    model.load_state_dict(state)
    metadata = dict(state_dict=state, best_epoch=best_epoch,
                    hidden_size=model.lstm.hidden_size, input_mean=mean.tolist(),
                    input_scale=scale.tolist())
    return metadata, probabilities(model, normalized), pd.DataFrame(history)


def confusion(table, prediction, threshold):
    truth = table.contact_label.to_numpy(bool)
    predicted = table[prediction].to_numpy() >= threshold
    tp = int((truth & predicted).sum())
    fp = int((~truth & predicted).sum())
    tn = int((~truth & ~predicted).sum())
    fn = int((truth & ~predicted).sum())
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    return dict(TP=tp, FP=fp, TN=tn, FN=fn, accuracy=(tp + tn) / len(table),
                contact_recall=recall, free_specificity=specificity,
                balanced_accuracy=(recall + specificity) / 2
                if recall is not None and specificity is not None else None)


def heldout_plot(test, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(12, 7), sharex='col', layout='constrained')
    fig.suptitle('31 mm tip contact · held-out pressure holds')
    for column, (label, name) in enumerate([(0, 'Free space'), (1, '31 mm tip obstacle')]):
        samples = test[test.contact_label == label]
        t = samples.time_s - samples.time_s.min()
        p, r, score = axes[:, column]
        p.set_title(name)
        p.step(t, samples.pressure_command_bar, where='post', color='#334155')
        p.set_ylim(-.06, 1.57)
        r.plot(t, samples.bend_y_residual_deg, color='#0f766e')
        r.axhline(0, color='#64748b', lw=.8)
        score.plot(t, samples.probability_with_y, label='With Bend Labs Y', color='#1d4ed8')
        score.plot(t, samples.probability_voltage_only, '--', label='Voltage only', color='#a8550b', alpha=.8)
        score.axhline(.5, color='#64748b', lw=.8)
        score.set_ylim(-.04, 1.04)
        score.set_xlabel('Seconds into held-out segment')
        for ax in (p, r, score):
            ax.grid(alpha=.22)
    for ax, label in zip(axes[:, 0], ['Command (bar)', 'Y residual (°)', 'Contact score']):
        ax.set_ylabel(label)
    axes[-1, 0].legend(loc='upper right')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train(free_run, obstacle_run, free_path, output, epochs):
    torch.set_num_threads(2)
    free = FreeBendingModel(free_path)
    length = free.checkpoint['sequence_length']
    free_digest = sha256(free_path)
    runs = [prepare_run(free_run, free, obstacle=False), prepare_run(obstacle_run, free, obstacle=True)]
    x = np.concatenate([r[0] for r in runs])
    table = pd.concat([r[1] for r in runs], ignore_index=True)
    audit = dict(free_space=runs[0][2], obstacle=runs[1][2], free_model=str(free_path.resolve()),
                 free_model_sha256=free_digest, unloaded_reference=free.baseline.tolist(),
                 reference_channels=TARGETS, input_features=FEATURES, sample_rate_hz=RATE,
                 sequence_length=length, window_seconds=(length-1)/RATE,
                 stride_seconds=STRIDE/RATE, max_sensor_age_ms=MAX_AGE_NS/1e6,
                 labels='All obstacle holds labelled contact, including zero pressure. See the obstacle label for the basis.',
                 limitations='One free run and one obstacle run with chronological holdouts. Labels describe the recorded setup; generalization to new runs or other heights is untested.')
    print('Eligible windows per split and label:', table.groupby(['split', 'contact_label']).size().to_dict(),
          flush=True)
    detector, table['probability_with_y'], history = fit_detector(x, table, epochs)
    _, table['probability_voltage_only'], voltage_history = fit_detector(x[:, :, :-1], table, epochs)
    output.mkdir(parents=True, exist_ok=False)
    dump_json(output/'dataset_manifest.json', audit)
    threshold = .5
    checkpoint = dict(**detector, kind=KIND, schema_version=1, feature_order=FEATURES,
                      sequence_length=length, sample_rate_hz=RATE, threshold=threshold,
                      free_model_sha256=free_digest, training_reference=free.baseline.tolist(),
                      nominal_obstacle_height_mm=31.,
                      dataset_manifest_sha256=sha256(output/'dataset_manifest.json'))
    torch.save(checkpoint, output/'model.pt')
    replay = TipContactPredictor(output/'model.pt').predict_batch(x)
    np.testing.assert_allclose(replay, table.probability_with_y, rtol=0, atol=1e-6)
    history.assign(inputs='with_y').pipe(
        lambda frame: pd.concat([frame, voltage_history.assign(inputs='voltage_only')])
    ).to_csv(output/'history.csv', index=False)
    holds = table.groupby(['run', 'split', 'contact_label', 'hold'], as_index=False).median(numeric_only=True)
    table.to_csv(output/'window_predictions.csv', index=False)
    holds[['run', 'split', 'contact_label', 'hold', 'pressure_command_bar',
           'probability_with_y', 'probability_voltage_only']].to_csv(output/'hold_predictions.csv', index=False)
    metrics = dict(threshold=threshold, best_epoch=detector['best_epoch'])
    for split in SPLITS:
        windows = table[table.split == split]
        by_hold = holds[holds.split == split]
        metrics[split] = {
            variant: {'windows': confusion(windows, f'probability_{variant}', threshold),
                      'holds': confusion(by_hold, f'probability_{variant}', threshold)}
            for variant in ('with_y', 'voltage_only')
        }
    zero = holds[(holds.split == 'test') & (holds.pressure_command_bar == 0)]
    metrics['heldout_zero_bar_holds_with_y'] = confusion(zero, 'probability_with_y', threshold)
    for run, record in zip((free_run, obstacle_run), runs):
        if any(sha256(run/file) != digest for file, digest in record[2]['sha256'].items()):
            raise ValueError(f'{run.name}: recording changed during training')
    if sha256(free_path) != free_digest:
        raise ValueError('Free-space checkpoint changed during training')
    dump_json(output/'metrics.json', metrics)
    heldout_plot(table[table.split == 'test'], output/'heldout_contact.png')
    print(json.dumps(metrics['test'], indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('free-run', 'obstacle-run', 'free-model', 'output'):
        parser.add_argument(f'--{option}', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=45)
    args = parser.parse_args()
    if args.epochs < 1 or args.output.exists():
        parser.error('Use a positive epoch count and a new output directory')
    train(args.free_run, args.obstacle_run, args.free_model, args.output, args.epochs)
