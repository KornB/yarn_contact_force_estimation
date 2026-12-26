"""Train the 31 mm along-length detector with voltage and bend-angle residuals."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import dump_json, fit_standardizer, sha256
from .model import ObstacleLSTM
from .train_free_bending import FreeBendingModel, RATE, SPLITS, SUPPORTED_LENGTHS
from .train_tip_contact_bending import FEATURES, prepare_run


KIND = 'along_length_contact_from_free_bending_residual_lstm'
PRESSURE_VOUT2_Y = ['pressure_command_bar', 'Vout2_residual_V', 'bend_y_residual_deg']


class LengthContactPredictor:
    def __init__(self, path):
        self.checkpoint = torch.load(path, weights_only=True, map_location='cpu')
        c = self.checkpoint
        self.length = c['sequence_length']
        feature_order = c['feature_order']
        if ((c['schema_version'], c['kind'], c['sample_rate_hz']) != (1, KIND, RATE)
                or feature_order not in (FEATURES, PRESSURE_VOUT2_Y) or self.length not in SUPPORTED_LENGTHS):
            raise ValueError('Expected a supported along-length Bend Labs checkpoint')
        self.input_columns = tuple(FEATURES.index(feature) for feature in feature_order)
        self.model = ObstacleLSTM(len(feature_order), c['hidden_size'], position_min=c.get('position_min_norm', 0.))
        self.model.load_state_dict(c['state_dict'])
        self.model.eval()
        self.mean = np.asarray(c['input_mean'], dtype=np.float32)
        self.scale = np.asarray(c['input_scale'], dtype=np.float32)
        self.threshold = c['threshold']

    @torch.inference_mode()
    def predict_batch(self, windows):
        """Select checkpoint features from the shared residual window."""
        x = np.asarray(windows, dtype=np.float32)
        if (x.ndim != 3 or x.shape[1:] != (self.length, len(FEATURES))
                or not len(x) or not np.isfinite(x).all()):
            raise ValueError(f'Expected finite {self.length} x {len(FEATURES)} residual windows')
        return predictions(self.model, torch.from_numpy((x[..., self.input_columns]-self.mean)/self.scale))


@torch.inference_mode()
def predictions(model, x):
    model.eval()
    batches = [model(batch) for batch in x.split(256)]
    logits, position = (torch.cat(items) for items in zip(*batches))
    return logits.sigmoid().numpy(), position.numpy()


def placement_classes(contact, position, anchors):
    nearest = np.abs(np.asarray(position)[:, None] - anchors).argmin(axis=1) + 1
    return np.where(contact, nearest, 0)


def fit_detector(x, table, epochs, anchors, outside_run=None):
    torch.manual_seed(42)
    train, validation = [np.flatnonzero(table.split == s) for s in SPLITS[:2]]
    mean, scale = fit_standardizer(x[train])
    normalized = torch.from_numpy((x-mean)/scale)
    contact = torch.from_numpy(table.contact_label.to_numpy(np.float32))
    position = torch.from_numpy(table.position_label.fillna(0).to_numpy(np.float32))
    classes = placement_classes(table.contact_label == 1, position.numpy(), anchors)
    if outside_run is not None:
        classes[table.run == outside_run] = len(anchors)+1
    counts = np.bincount(classes[train], minlength=len(anchors)+1)
    if np.any(counts == 0):
        raise ValueError('Missing a contact position or no-contact class in training')
    weights = torch.from_numpy((len(train) / (len(counts)*counts))[classes].astype(np.float32))
    loader = DataLoader(TensorDataset(normalized[train], contact[train], position[train], weights[train]),
                        batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(42))
    model = ObstacleLSTM(x.shape[-1], hidden_size=32, position_min=float(anchors[0]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)

    def loss(logits, estimate, present, coordinate, w):
        classification = nn.functional.binary_cross_entropy_with_logits(logits, present, reduction='none')
        regression = nn.functional.smooth_l1_loss(estimate, coordinate, beta=.1, reduction='none')
        return (w*(classification + 4*present*regression)).mean()

    history, best_state = [], None
    best_loss, best_epoch = float('inf'), 0
    for epoch in range(1, epochs+1):
        model.train()
        for inputs, present, coordinate, w in loader:
            optimizer.zero_grad(set_to_none=True)
            value = loss(*model(inputs), present, coordinate, w)
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            outputs = [model(batch) for batch in normalized[validation].split(256)]
            logits, estimate = (torch.cat(items) for items in zip(*outputs))
            score = float(loss(logits, estimate, contact[validation], position[validation], weights[validation]))
        if not np.isfinite(score):
            raise ValueError('Nonfinite validation loss')
        history.append(dict(epoch=epoch, validation_loss=score))
        if score < best_loss - 1e-6:
            best_loss, best_epoch = score, epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0:
            print(f'Epoch {epoch}, validation loss {score:.5f} (best epoch {best_epoch})', flush=True)
        if epoch - best_epoch >= 12:
            break
    model.load_state_dict(best_state)
    return dict(state_dict=best_state, best_epoch=best_epoch, hidden_size=model.lstm.hidden_size,
                input_mean=mean.tolist(), input_scale=scale.tolist()), pd.DataFrame(history)


def evaluate(table, threshold, anchors):
    actual_position = table.position_label.to_numpy()
    contact = table.contact_label.to_numpy(bool)
    predicted_contact = table.contact_score.to_numpy() >= threshold
    predicted_position = table.position_estimate.to_numpy()
    truth = placement_classes(contact, np.nan_to_num(actual_position), anchors)
    predicted = placement_classes(predicted_contact, predicted_position, anchors)
    confusion = np.zeros((len(anchors)+1, len(anchors)+1), dtype=int)
    np.add.at(confusion, (truth, predicted), 1)
    error = np.abs(actual_position[contact]-predicted_position[contact])
    return dict(confusion=confusion.tolist(), count=len(table),
                contact_accuracy=float(np.mean(contact == predicted_contact)),
                contact_recall=float(np.mean(predicted_contact[contact])),
                free_specificity=float(np.mean(~predicted_contact[~contact])),
                position_MAE_norm=float(np.mean(error)), position_MAE_mm_on_70mm_beam=float(35*np.mean(error)),
                position_and_contact_accuracy=float(np.mean(truth == predicted)))


def plot_test(holds, report, anchors, labels, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ax, position) = plt.subplots(1, 2, figsize=(10, 4.8), layout='constrained')
    matrix = np.asarray(report['confusion'])
    ax.imshow(matrix, cmap='Blues')
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel('Estimated class')
    ax.set_ylabel('Recording label')
    for (i, j), count in np.ndenumerate(matrix):
        ax.text(j, i, str(count), ha='center', va='center',
                color='white' if count > .5*matrix.max() else '#172554')
    test = holds[holds.contact_label == 1]
    for anchor, name, color in zip(anchors, labels[1:], ('#2563eb', '#7c3aed', '#0f766e', '#b45309')):
        subset = test[test.position_label == anchor]
        position.scatter(subset.pressure_command_bar, subset.position_estimate, color=color, label=name, alpha=.75)
        position.axhline(anchor, color=color, linewidth=.8, alpha=.35)
    position.set_ylim(-.05, 1.05)
    position.set_yticks(anchors, labels[1:])
    position.set_xlabel('Pressure command (bar)')
    position.set_ylabel('Estimated position')
    position.legend()
    position.grid(alpha=.2)
    fig.suptitle('31 mm obstacle position · held-out pressure holds')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train(args):
    torch.set_num_threads(2)
    free = FreeBendingModel(args.free_model)
    length = free.checkpoint['sequence_length']
    free_digest = sha256(args.free_model)
    feature_order = PRESSURE_VOUT2_Y if args.features == 'pressure_vout2_y' else FEATURES
    feature_columns = [FEATURES.index(feature) for feature in feature_order]
    obstacle_baseline = None
    obstacle_reference = None
    if args.obstacle_reference_model is not None:
        source = args.obstacle_reference_model
        obstacle_baseline = FreeBendingModel(source).baseline
        obstacle_reference = dict(path=str(source.resolve()), sha256=sha256(source),
                                  baseline=obstacle_baseline.tolist())
    placements = []
    if args.midpoint_run is not None:
        placements.append((args.midpoint_run, 0., 1., '4/8'))
    if args.five_eighths_run is not None:
        placements.append((args.five_eighths_run, .25, .6, '5/8'))
    placements.extend([(args.six_eighths_run, .5, .2, '6/8'), (args.tip_run, 1., 0., 'Tip')])
    inputs = [args.free_run, *(run for run, *_ in placements)]
    anchors = np.array([position for _, position, _, _ in placements], dtype=np.float32)
    labels = ['No contact', *(name for _, _, _, name in placements)]
    records = [prepare_run(run, free, obstacle=i > 0, along_length=True,
                           baseline=obstacle_baseline if i > 0 else None) for i, run in enumerate(inputs)]
    expected = [(None, None), *((position, onset) for _, position, onset, _ in placements)]
    if [(r[2]['position_norm'], r[2]['contact_from_bar']) for r in records] != expected:
        raise ValueError('Recording labels do not match the specified positions and contact onset pressures')
    x = np.concatenate([r[0] for r in records])
    table = pd.concat([r[1] for r in records], ignore_index=True)
    outside_run = None
    if args.midpoint_negative_run is not None:
        run = args.midpoint_negative_run
        outside_x, outside, audit_record = prepare_run(run, free, obstacle=True, along_length=True,
                                                       baseline=obstacle_baseline)
        if audit_record['position_norm'] != 0. or audit_record['contact_from_bar'] != 1. or run in inputs:
            raise ValueError('Expected a separate confirmed midpoint recording for outside-region examples')
        audit_record['training_role'] = 'outside_detection_region'
        outside['contact_label'] = 0
        outside['position_label'] = np.nan
        x = np.concatenate([x, outside_x])
        table = pd.concat([table, outside], ignore_index=True)
        inputs.append(run)
        records.append((outside_x, outside, audit_record))
        outside_run = run.name
    print(table.groupby(['split', 'contact_label', 'position_label'], dropna=False).size(), flush=True)
    fitted, history = fit_detector(x[..., feature_columns], table, args.epochs, anchors, outside_run)
    args.output.mkdir(parents=True, exist_ok=False)
    audit = dict(runs=[r[2] for r in records], free_model=str(args.free_model.resolve()),
                 free_model_sha256=free_digest, reference=free.baseline.tolist(),
                 obstacle_reference_model=obstacle_reference, feature_order=feature_order,
                 sample_rate_hz=RATE, sequence_length=length, window_seconds=(length-1)/RATE,
                 threshold_boundary='Inclusive', position_anchors=anchors.tolist(),
                 excluded_after_contact_label_changes_s=1.0, outside_detection_region_run=outside_run,
                 limitations='Contact labels reflect operator-reported pressure thresholds. '
                 'Chronological holdouts are from the same recordings. '
                 'Positions between anchors and recordings at other heights are unverified.')
    dump_json(args.output/'dataset_manifest.json', audit)
    threshold = .5
    checkpoint = dict(**fitted, kind=KIND, schema_version=1, feature_order=feature_order,
                      sequence_length=length, sample_rate_hz=RATE, threshold=threshold,
                      nominal_obstacle_height_mm=31., free_model_sha256=free_digest,
                      position_anchors=anchors.tolist(), position_min_norm=float(anchors[0]),
                      dataset_manifest_sha256=sha256(args.output/'dataset_manifest.json'))
    torch.save(checkpoint, args.output/'model.pt')
    saved = LengthContactPredictor(args.output/'model.pt')
    table['contact_score'], table['position_estimate'] = saved.predict_batch(x)
    table['position_if_contact'] = table.position_estimate.where(table.contact_score >= threshold)
    holds = table.groupby(['run', 'split', 'hold'], as_index=False).median(numeric_only=True)
    holds['position_if_contact'] = holds.position_estimate.where(holds.contact_score >= threshold)
    metrics = {split: {
        'windows': evaluate(table[table.split==split], threshold, anchors),
        'holds': evaluate(holds[holds.split==split], threshold, anchors),
    } for split in SPLITS}
    for run, record in zip(inputs, records):
        assert all(sha256(run/name)==digest for name, digest in record[2]['sha256'].items())
    assert sha256(args.free_model)==free_digest
    metrics.update(best_epoch=fitted['best_epoch'], threshold=threshold, confusion_order=labels)
    dump_json(args.output/'metrics.json', metrics)
    table.to_csv(args.output/'window_predictions.csv', index=False)
    holds.to_csv(args.output/'hold_predictions.csv', index=False)
    history.to_csv(args.output/'history.csv', index=False)
    plot_test(holds[holds.split=='test'], metrics['test']['holds'], anchors, labels, args.output/'heldout_positions.png')
    print(json.dumps(metrics['test'], indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('free-run', 'six-eighths-run', 'tip-run', 'free-model', 'output'):
        parser.add_argument(f'--{option}', type=Path, required=True)
    midpoint = parser.add_mutually_exclusive_group()
    midpoint.add_argument('--midpoint-run', type=Path)
    midpoint.add_argument('--midpoint-negative-run', type=Path)
    parser.add_argument('--five-eighths-run', type=Path)
    parser.add_argument('--features', choices=['full', 'pressure_vout2_y'], default='full')
    parser.add_argument('--obstacle-reference-model', type=Path,
                        help='Free-space checkpoint carrying the unloaded reference for the obstacle recordings')
    parser.add_argument('--epochs', type=int, default=65)
    args = parser.parse_args()
    if args.midpoint_run is None and args.five_eighths_run is None:
        parser.error('Specify a midpoint or 5/8 recording for the lower position anchor')
    if args.epochs < 1 or args.output.exists():
        parser.error('Use a positive epoch count and a new output directory')
    train(args)
