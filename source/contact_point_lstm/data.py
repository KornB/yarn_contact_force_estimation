"""Audited source loading and causal, split-aware measurement windows.

Pressure uses the last successful serial write, voltage the last received sample.
Both are selected at or before each grid timestamp; no interpolation is used.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


SPLITS = ('train', 'validation', 'test')
LABEL_CONVENTION = {
    'reference': 'midpoint_to_tip',
    'formula': 'position = 2 * position_from_base - 1',
    'midpoint': 0.0,
    'tip': 1.0,
    'no_obstacle_position': None,
    'meaning': 'run-level obstacle placement; instantaneous physical contact unknown',
}


def label_convention(config):
    minimum = config.get('detection_min_position_from_base')
    if minimum is None:
        return dict(LABEL_CONVENTION)
    return {**LABEL_CONVENTION,
            'detection_min_position_from_base': float(minimum),
            'negative_display_label': 'No contact',
            'meaning': 'Run-level placement in detection region; negative includes excluded placements; physical contact unknown',
            'negative_definition': 'No obstacle or placement below the configured detection region'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    for name in ('logs_dir', 'output_root'):
        config[name] = str((path.parent / config[name]).resolve())
    validate_config(config)
    return config


def validate_config(c):
    if c.get('schema_version') != 1:
        raise ValueError('Unsupported configuration schema')
    if c.get('input_mode', 'voltage') not in ('voltage', 'free_motion_residual'):
        raise ValueError('Unsupported contact model input_mode')
    if c.get('input_mode') == 'free_motion_residual' and (c.get('reference_mode') != 'shared_no_obstacle'
            or not c.get('include_voltage_difference') or len(c.get('free_motion_model_sha256', '')) != 64):
        raise ValueError('Residual input requires shared reference, voltage difference and frozen forward-model hash')
    positive = ('sample_rate_hz', 'stride_seconds', 'max_sample_age_seconds',
                'max_native_gap_seconds', 'baseline_seconds', 'learning_rate',
                'huber_delta', 'position_loss_weight', 'position_tolerance')
    for key in positive:
        if not np.isfinite(c[key]) or c[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    for key in ('hidden_size', 'num_layers', 'batch_size', 'epochs', 'patience', 'cpu_threads'):
        if not isinstance(c[key], int) or isinstance(c[key], bool) or c[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if c['split_mode'] not in ('blocked', 'groups'):
        raise ValueError('split_mode must be blocked or groups')
    fractions = np.array(c['split_fractions'], dtype=float)
    if fractions.shape != (3,) or np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1):
        raise ValueError('split_fractions must have three positive values summing to 1')
    if not 0 <= c['dropout'] < 1 or not 0 < c['presence_threshold'] < 1:
        raise ValueError('Invalid dropout or presence threshold')
    if c['position_loss'] not in ('huber', 'mse') or c['weight_decay'] < 0:
        raise ValueError('Invalid loss or weight decay')
    if not c['window_seconds'] or any(not np.isfinite(w) or w <= 0 for w in c['window_seconds']):
        raise ValueError('window_seconds must contain positive finite durations')
    if c['device'] not in ('auto', 'cpu', 'cuda'):
        raise ValueError('device must be auto, cpu or cuda')
    runs = [r['run'] for r in c['recordings']]
    if not runs or len(runs) != len(set(runs)):
        raise ValueError('Recordings must be nonempty and unique')
    for r in c['recordings']:
        if Path(r['run']).name != r['run']:
            raise ValueError('run must be a recording directory name')
        value = r['position_from_base']
        if value is not None and (not np.isfinite(value) or not 0.5 <= value <= 1):
            raise ValueError('Obstacle positions must be between midpoint and tip')
    if c.get('reference_mode', 'raw') not in ('raw', 'shared_no_obstacle'):
        raise ValueError('Unsupported reference_mode')
    if c.get('reference_mode') == 'shared_no_obstacle':
        ref = np.asarray(c.get('shared_reference_V', []), dtype=float)
        if c['subtract_baseline'] or ref.shape != (2,) or not np.isfinite(ref).all() or np.any((ref < 0) | (ref > 5)):
            raise ValueError('Shared reference requires two finite voltages and subtract_baseline=false')
        if c.get('reference_run') not in [r['run'] for r in c['recordings'] if r['position_from_base'] is None]:
            raise ValueError('reference_run must identify a configured no-obstacle recording')
        source = c.get('shared_reference_source', 'recording_initial_zero')
        if source not in ('recording_initial_zero', 'operator_fixed'):
            raise ValueError('Unsupported shared_reference_source')
        if source == 'operator_fixed' and not str(c.get('shared_reference_note', '')).strip():
            raise ValueError('Operator-fixed reference requires a provenance note')
    minimum = c.get('detection_min_position_from_base')
    if minimum is not None:
        if isinstance(minimum, bool) or not isinstance(minimum, (float, int)) or not np.isfinite(minimum) or not .5 <= minimum < 1:
            raise ValueError('Detection minimum must be a base-relative position in [0.5, 1)')
        if not np.isclose(c.get('position_output_min', 0), 2 * minimum - 1):
            raise ValueError('position_output_min must match the unchanged midpoint-to-tip coordinates')
    _integer_samples(c['stride_seconds'], c['sample_rate_hz'])


def _integer_samples(seconds, rate):
    samples = seconds * rate
    if not np.isclose(samples, round(samples), rtol=0, atol=1e-8):
        raise ValueError('Duration must be an integer multiple of the sampling period')
    return int(round(samples))


def position_target(from_base):
    if from_base is None:
        return None
    if not 0.5 <= from_base <= 1:
        raise ValueError('Position is outside the supported midpoint-to-tip region')
    return 2.0 * from_base - 1.0


def feature_names(c):
    if c.get('input_mode') == 'free_motion_residual':
        names = ['pressure_command_bar', 'residual_Vout2_V', 'residual_Vout3_V']
        return names + (['residual_Vout2_minus_Vout3_V'] if c['include_voltage_difference'] else [])
    prefix = 'delta_' if c['subtract_baseline'] else ''
    if c.get('reference_mode') == 'shared_no_obstacle':
        prefix = 'relative_'
    result = ['pressure_command_bar', prefix + 'Vout2_V', prefix + 'Vout3_V']
    if c['include_voltage_difference']:
        result.append(prefix + 'Vout2_minus_Vout3_V')
    return result


def transform_features(pressure, voltages, c, baseline):
    v = np.asarray(voltages, dtype=np.float64).copy()
    if c.get('reference_mode') == 'shared_no_obstacle':
        v -= np.asarray(c['shared_reference_V'], dtype=float)
    elif c['subtract_baseline']:
        v -= baseline
    result = np.column_stack((pressure, v))
    if c['include_voltage_difference']:
        result = np.column_stack((result, v[:, 0] - v[:, 1]))
    return result.astype(np.float32)


def causal_indices(source_ns, grid_ns, max_age_ns):
    """Return latest source index and freshness, never a future source sample."""
    indices = np.searchsorted(source_ns, grid_ns, side='right') - 1
    safe = np.maximum(indices, 0)
    valid = (indices >= 0) & (grid_ns - source_ns[safe] <= max_age_ns)
    return indices, valid


def load_recording(entry, c):
    root = Path(c['logs_dir']).resolve()
    run = (root / entry['run']).resolve()
    if run.parent != root:
        raise ValueError('Recording path escapes log directory')
    labels = json.loads((run / 'labels.json').read_text())
    manifest = json.loads((run / 'manifest.json').read_text())
    if manifest['status'] != 'closed' or manifest.get('error') or manifest['settings']['dry_run']:
        raise ValueError(f'{run.name}: need a closed, error-free real recording')
    if labels['recording_id'] != run.name or labels['condition'] != entry['condition']:
        raise ValueError(f'{run.name}: configured label does not match source labels')
    if labels.get('scope') != 'entire_recording':
        raise ValueError('Only explicitly labelled whole recordings are supported')
    if any(labels.get(key) != value for key, value in manifest['run_labels'].items()):
        raise ValueError('Manifest and labels.json disagree')
    present = labels['obstacle_present']
    if not isinstance(present, bool) or present != (entry['position_from_base'] is not None):
        raise ValueError('Presence and position targets disagree')
    existing = labels.get('nominal_position_fraction_from_base')
    if existing is not None and existing != entry['position_from_base']:
        raise ValueError('Configured base-relative position disagrees with annotation')
    if present and existing is None and labels.get('obstacle_location') != 'tip':
        raise ValueError('Missing source position annotation')
    if present and labels.get('obstacle_location') == 'tip' and entry['position_from_base'] != 1:
        raise ValueError('Tip must have base-relative position 1')
    for name, digest in labels['raw_data_sha256'].items():
        if Path(name).name != name or sha256(run / name) != digest:
            raise ValueError(f'{run.name}: raw source hash mismatch: {name}')
    if sha256(run / 'manifest.before_labels.json') != labels['original_manifest_sha256']:
        raise ValueError('Original annotation provenance mismatch')
    samples = pd.read_csv(run / 'samples.csv')
    commands = pd.read_csv(run / 'commands.csv', keep_default_na=False)
    stamps = samples['host_monotonic_ns'].to_numpy(dtype=np.int64)
    if len(stamps) < 2 or np.any(np.diff(stamps) <= 0):
        raise ValueError('Samples must have strictly increasing timestamps')
    values = samples[['pressure_command_bar', 'Vout2_V', 'Vout3_V']].to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any((values[:, 0] < 0) | (values[:, 0] > 1.5)):
        raise ValueError('Invalid pressure/voltage values')
    writes = commands[(commands['frame_hex'] != '') &
                      commands['write_status'].isin(['sent_unverified', 'echo_verified'])].copy()
    write_ns = writes['host_monotonic_ns'].to_numpy(dtype=np.int64)
    if len(write_ns) < 3 or np.any(np.diff(write_ns) <= 0):
        raise ValueError('Need ordered actual pressure writes')
    changes = writes[writes['reason'] == 'command']
    change_ns = changes['host_monotonic_ns'].to_numpy(dtype=np.int64)
    if len(change_ns) < 4 or float(changes.iloc[-1]['pressure_command_bar']) != 0:
        raise ValueError('Need a completed multi-step sequence with terminal zero')
    first, last = int(change_ns[0]), int(change_ns[-1])
    inside = writes[(writes['host_monotonic_ns'] >= first) & (writes['host_monotonic_ns'] < last)]
    if not inside['reason'].isin(['command', 'refresh']).all():
        raise ValueError('Interrupted sequence: select/relabel complete trials explicitly')
    # Refreshes repeat the last actual setpoint; they are writes, not new holds.
    refresh = writes['reason'] == 'refresh'
    preceding = writes['pressure_command_bar'].astype(float).shift()
    if refresh.any() and not np.allclose(writes.loc[refresh, 'pressure_command_bar'].astype(float),
                                        preceding[refresh], atol=1e-9, rtol=0):
        raise ValueError('A refresh changed the pressure setpoint')
    base_mask = (stamps >= first - round(c['baseline_seconds'] * 1e9)) & (stamps < first)
    if base_mask.sum() < 10 or not np.all(values[base_mask, 0] == 0):
        raise ValueError('Need a valid initial zero-command baseline interval')
    baseline = values[base_mask, 1:].mean(axis=0)
    if (c.get('reference_mode') == 'shared_no_obstacle' and entry['run'] == c['reference_run']
            and c.get('shared_reference_source', 'recording_initial_zero') == 'recording_initial_zero'):
        if not np.allclose(baseline, c['shared_reference_V'], atol=1e-10, rtol=0):
            raise ValueError('Shared training reference does not match its no-obstacle source')
    dt = round(1e9 / c['sample_rate_hz'])
    if not np.isclose(dt * c['sample_rate_hz'], 1e9, rtol=0, atol=1):
        raise ValueError('sample_rate_hz must have a representable nanosecond period')
    grid_ns = np.arange(first, last, dt, dtype=np.int64)
    ix, valid = causal_indices(stamps, grid_ns, round(c['max_sample_age_seconds'] * 1e9))
    safe = np.maximum(ix, 0)
    native_segment = np.r_[0, np.cumsum(np.diff(stamps) > round(c['max_native_gap_seconds'] * 1e9))]
    pressure_ix, pressure_valid = causal_indices(write_ns, grid_ns, np.iinfo(np.int64).max)
    pressure = writes['pressure_command_bar'].to_numpy(dtype=float)[np.maximum(pressure_ix, 0)]
    if not pressure_valid.all() or not np.isfinite(pressure).all() or np.any((pressure < 0) | (pressure > 1.5)):
        raise ValueError('Pressure-write alignment failed')
    # Independently confirm that each logged sample agrees with preceding actual writes.
    sample_pi, sample_pvalid = causal_indices(write_ns, stamps, np.iinfo(np.int64).max)
    written = writes['pressure_command_bar'].to_numpy(dtype=float)[np.maximum(sample_pi, 0)]
    if not sample_pvalid.all() or not np.allclose(written, values[:, 0], atol=1e-9, rtol=0):
        raise ValueError('Logged pressure disagrees with command history')
    x = transform_features(pressure, values[safe, 1:], c, baseline)
    age_ns = grid_ns - stamps[safe]
    group = entry.get('group_id', entry['run'])
    detectable = present and (c.get('detection_min_position_from_base') is None or
                              entry['position_from_base'] >= c['detection_min_position_from_base'])
    info = {
        'run': run.name, 'condition': entry['condition'], 'group_id': group,
        'obstacle_present': detectable, 'position_from_base': entry['position_from_base'],
        'position_midpoint_to_tip': position_target(entry['position_from_base']) if detectable else None,
        'source_path': str(run), 'labels': labels,
        'source_sha256': {name: sha256(run / name) for name in (
            'samples.csv', 'commands.csv', 'arduino_raw.jsonl', 'labels.json',
            'manifest.json', 'manifest.before_labels.json')},
        'native_samples': len(stamps), 'pressure_holds': len(change_ns) - 1,
        'zero_holds': int((changes.iloc[:-1]['pressure_command_bar'].astype(float) == 0).sum()),
        'median_native_period_seconds': float(np.median(np.diff(stamps)) / 1e9),
        'max_native_gap_seconds': float(np.diff(stamps).max() / 1e9),
        'grid_points': len(grid_ns), 'stale_grid_points': int((~valid).sum()),
        'baseline_Vout2_Vout3': baseline.tolist(), 'baseline_samples': int(base_mask.sum()),
        'baseline_start_monotonic_ns': int(stamps[base_mask][0]),
        'baseline_end_monotonic_ns': int(stamps[base_mask][-1]),
        'baseline_available_before_monotonic_ns': first,
        'trajectory_start_monotonic_ns': first, 'trajectory_end_monotonic_ns': last,
    }
    if c.get('detection_min_position_from_base') is not None:
        info.update(source_obstacle_present=present,
                    source_position_midpoint_to_tip=position_target(entry['position_from_base']),
                    training_target_policy=label_convention(c))
    return dict(info=info, x=x, grid_ns=grid_ns, valid=valid,
                source_ix=ix, source_ns=stamps[safe], age_ns=age_ns,
                native_segment=native_segment[safe], change_ns=change_ns,
                pressure=pressure, baseline=baseline)


def split_intervals(record, c, holdout_position=None):
    info = record['info']
    steps = record['change_ns']
    begin, end = int(steps[0]), int(steps[-1])
    if holdout_position is not None:
        target = info['position_midpoint_to_tip']
        if target is not None and np.isclose(target, holdout_position):
            return [('test', begin, end)]
        # Hyperparameters use only earlier/later blocks of non-held locations.
        boundary = int(steps[int((len(steps) - 1) * 0.8)])
        return [('train', begin, boundary), ('validation', boundary, end)]
    if c['split_mode'] == 'groups':
        split = c['group_assignments'].get(info['group_id'])
        if split not in SPLITS:
            raise ValueError(f"Assign group {info['group_id']} to train, validation or test")
        return [(split, begin, end)]
    n = len(steps) - 1
    a = int(n * c['split_fractions'][0])
    b = int(n * sum(c['split_fractions'][:2]))
    if not 0 < a < b < n:
        raise ValueError('Too few pressure holds for separated temporal blocks')
    return [('train', begin, int(steps[a])), ('validation', int(steps[a]), int(steps[b])),
            ('test', int(steps[b]), end)]


def build_windows(records, c, seconds, holdout_position=None):
    span = _integer_samples(seconds, c['sample_rate_hz'])
    length = span + 1
    stride = _integer_samples(c['stride_seconds'], c['sample_rate_hz'])
    if length < 2 or stride < 1:
        raise ValueError('Need at least two points per window and a positive stride')
    if holdout_position is not None:
        targets = [r['info']['position_midpoint_to_tip'] for r in records]
        if holdout_position not in targets or not 0 < holdout_position < 1:
            raise ValueError('Interpolation holdout must be a recorded interior position')
    arrays = {k: [] for k in ('X', 'presence', 'position', 'split', 'run', 'condition',
              'start_ns', 'end_ns', 'source_start_row', 'source_end_row',
              'source_end_ns', 'source_age_seconds', 'pressure_bar', 'grid_start', 'grid_end')}
    audits = []
    for r in records:
        per_run = {**r['info'], 'intervals': [], 'accepted_windows': {},
                   'rejected_gap_or_stale_windows': {}}
        for split, begin, end in split_intervals(r, c, holdout_position):
            start_grid = int(np.searchsorted(r['grid_ns'], begin))
            end_grid = int(np.searchsorted(r['grid_ns'], end))
            per_run['intervals'].append({'split': split, 'begin_ns': begin, 'end_ns_exclusive': end})
            accepted = rejected = 0
            for a in range(start_grid, end_grid - span, stride):
                b = a + span
                # A baseline is known before the first input, including validation/test runs.
                good = (r['valid'][a:b + 1].all() and
                        r['native_segment'][a] == r['native_segment'][b] and
                        r['source_ns'][a] >= begin and r['source_ns'][b] < end)
                if not good:
                    rejected += 1
                    continue
                row = {
                    'X': r['x'][a:b + 1], 'presence': float(r['info']['obstacle_present']),
                    'position': (r['info']['position_midpoint_to_tip']
                                 if r['info']['obstacle_present'] else np.nan),
                    'split': split, 'run': r['info']['run'], 'condition': r['info']['condition'],
                    'start_ns': r['grid_ns'][a], 'end_ns': r['grid_ns'][b],
                    'source_start_row': r['source_ix'][a], 'source_end_row': r['source_ix'][b],
                    'source_end_ns': r['source_ns'][b], 'source_age_seconds': r['age_ns'][b] / 1e9,
                    'pressure_bar': r['pressure'][b], 'grid_start': a, 'grid_end': b,
                }
                for key, value in row.items():
                    arrays[key].append(value)
                accepted += 1
            per_run['accepted_windows'][split] = accepted
            per_run['rejected_gap_or_stale_windows'][split] = rejected
        audits.append(per_run)
    if not arrays['X']:
        raise ValueError('No valid windows')
    result = {key: np.asarray(value) for key, value in arrays.items()}
    result['X'] = result['X'].astype(np.float32)
    result['presence'] = result['presence'].astype(np.float32)
    result['position'] = result['position'].astype(np.float32)
    for split in SPLITS:
        mask = result['split'] == split
        if not mask.any():
            raise ValueError(f'No {split} windows survive')
        if split != 'test' or holdout_position is None:
            if set(result['presence'][mask]) != {0.0, 1.0}:
                raise ValueError(f'{split} requires both obstacle and no-obstacle examples')
        if c['split_mode'] == 'groups' and holdout_position is None:
            expected = set(result['condition'])
            if set(result['condition'][mask]) != expected:
                raise ValueError(f'{split} lacks conditions; collect independent repeats of every case')
    verify_disjoint_sources(result)
    if holdout_position is not None:
        protocol = 'exploratory_leave_one_position_out'
        limitation = ('Whole unseen position/recording held out; remaining recordings use disjoint '
                      'temporal train/validation blocks. Position and recording effects are confounded. '
                      'Held-out test has no no-obstacle examples; it cannot assess false positives.')
    elif c['split_mode'] == 'blocked':
        protocol = 'exploratory_within_recording_temporal_blocks'
        limitation = ('The same six physical setups occur in all splits. Disjoint input samples '
                      'prevent direct window leakage but do not establish new-recording/session accuracy.')
    else:
        protocol = 'user_assigned_independent_groups'
        limitation = ('Independence depends on correctly supplied group_id metadata. Group repeated '
                      'trials from the same setup/session together when evaluating session generalization.')
    audit = {'window_seconds': seconds, 'sequence_length': length,
             'sample_rate_hz': c['sample_rate_hz'], 'stride_seconds': c['stride_seconds'],
             'feature_order': feature_names(c), 'label_convention': label_convention(c),
             'protocol': protocol, 'limitations': limitation, 'holdout_position': holdout_position,
             'causal_resampling': 'latest sample and actual written pressure at/before each grid time',
             'window_state': 'zero recurrent state per window; no persistent state across windows',
             'split_window_counts': {s: int((result['split'] == s).sum()) for s in SPLITS},
             'source_sample_ranges_disjoint_across_splits': True, 'recordings': audits}
    return result, audit


def verify_disjoint_sources(arrays):
    for run in np.unique(arrays['run']):
        prior_end = -1
        for split in SPLITS:
            mask = (arrays['run'] == run) & (arrays['split'] == split)
            if mask.any():
                first = arrays['source_start_row'][mask].min()
                last = arrays['source_end_row'][mask].max()
                if first <= prior_end:
                    raise ValueError('An original sensor sample is shared between splits')
                prior_end = last


def fit_standardizer(x_train):
    flat = x_train.reshape(-1, x_train.shape[-1]).astype(np.float64)
    mean = flat.mean(axis=0)
    scale = flat.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return mean.astype(np.float32), scale.astype(np.float32)


def save_prepared(folder, arrays, audit):
    np.savez_compressed(folder / 'sequences.npz', **arrays)
    pd.DataFrame({k: v for k, v in arrays.items() if k != 'X'}).to_csv(
        folder / 'windows.csv', index=False, na_rep='')
    dump_json(folder / 'dataset_manifest.json', audit)
