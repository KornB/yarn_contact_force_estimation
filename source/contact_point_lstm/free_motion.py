"""Pressure-only forward LSTM and offline training: python -m contact_point_lstm.free_motion."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import build_windows, dump_json, fit_standardizer, load_config, load_recording, sha256
from .pressure_memory import FEATURES, PressureMemory

FIELDS = '''free_motion_enabled free_motion_valid free_motion_invalid_reason free_motion_model_id
free_motion_expected_delta_Vout2_V free_motion_expected_delta_Vout3_V
free_motion_expected_Vout2_V free_motion_expected_Vout3_V
free_motion_residual_Vout2_V free_motion_residual_Vout3_V
free_motion_score free_motion_threshold free_motion_anomaly free_motion_inference_ms'''.split()


class FreeMotionLSTM(nn.Module):
    def __init__(self, hidden_size=24, outputs=2):
        super().__init__()
        self.lstm = nn.LSTM(len(FEATURES), hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, outputs)

    def forward(self, x):
        return self.output(self.lstm(x)[0][:, -1])


class FreeMotionModel:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.checkpoint = torch.load(self.path, map_location='cpu', weights_only=True)
        c = self.checkpoint
        if c.get('kind') != 'pressure_only_free_motion_lstm' or c.get('feature_order') != FEATURES:
            raise ValueError('Unsupported free-motion checkpoint')
        self.model = FreeMotionLSTM(c['hidden_size'])
        self.model.load_state_dict(c['state_dict']); self.model.eval()
        self.model_id = sha256(self.path)[:16]
        self.mean = np.asarray(c['input_mean'], dtype=np.float32)
        self.scale = np.asarray(c['input_scale'], dtype=np.float32)
        self.y_mean = np.asarray(c['target_mean'], dtype=np.float32)
        self.y_scale = np.asarray(c['target_scale'], dtype=np.float32)
        self.anchor = np.asarray(c.get('zero_anchor_normalized', [0., 0.]), dtype=np.float32)
        self.target_offset = np.asarray(c.get('target_at_rest_V', [0., 0.]), dtype=np.float32)
        if (self.mean.shape != (4,) or self.scale.shape != (4,) or self.y_mean.shape != (2,)
                or self.y_scale.shape != (2,) or not all(np.isfinite(v).all() for v in
                [self.mean, self.scale, self.y_mean, self.y_scale]) or np.any(self.scale <= 0) or np.any(self.y_scale <= 0)):
            raise ValueError('Invalid free-motion scalers')
        if self.target_offset.shape != (2,) or not np.isfinite(self.target_offset).all():
            raise ValueError('Invalid free-motion target reference offset')

    @torch.inference_mode()
    def predict_target(self, windows):
        """Predict V minus this checkpoint's training target reference."""
        x = np.asarray(windows, dtype=np.float32)
        if x.ndim != 3 or x.shape[1:] != (self.checkpoint['sequence_length'], 4) or not np.isfinite(x).all():
            raise ValueError('Invalid free-motion pressure window')
        out = []
        for start in range(0, len(x), 128):
            batch = torch.from_numpy((x[start:start+128]-self.mean)/self.scale)
            out.append((self.model(batch).numpy()-self.anchor)*self.y_scale+self.y_mean)
        return np.concatenate(out)

    def predict(self, windows):
        """Physical change from the unloaded baseline, suitable for live reference capture."""
        return self.predict_target(windows)-self.target_offset

    def score(self, residual):
        return np.max(np.abs(residual)/np.asarray(self.checkpoint['residual_scale_V']), axis=-1)


def prepare(config, vout3_reference=None):
    records = [load_recording(e, config) for e in config['recordings']]
    free = [r for r in records if r['info']['labels']['obstacle_present'] is False]
    if len(free) != 1:
        raise ValueError('This pilot requires exactly one explicitly labelled no-obstacle recording')
    baseline = np.asarray(free[0]['baseline'])
    arrays, audit = build_windows(records, config, 4.)
    x = np.empty((len(arrays['X']), arrays['X'].shape[1], 4), dtype=np.float32)
    for r in records:
        memory = PressureMemory()
        context = np.stack([memory.step(int(t), float(p)) for t, p in zip(r['grid_ns'], r['pressure'])])
        mask = np.flatnonzero(arrays['run'] == r['info']['run'])
        ix = arrays['grid_start'][mask, None] + np.arange(x.shape[1])[None, :]
        x[mask] = context[ix]
    # The same unloaded training baseline for every run; obstacle runs are never independently zeroed.
    target_reference = baseline.copy()
    if vout3_reference is not None:
        if not np.isfinite(vout3_reference):
            raise ValueError('Vout3 target reference must be finite')
        target_reference[1] = float(vout3_reference)
    y = arrays['X'][:, -1, 1:3].astype(np.float64) + np.asarray(config['shared_reference_V']) - target_reference
    free_mask = arrays['run'] == free[0]['info']['run']
    return arrays, x, y.astype(np.float32), free_mask, audit, baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config_reference_5_8_v3_3p6.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--vout3-reference', type=float, default=None,
                        help='Optional target Vout3 minus this reference; live output still returns change from actual unloaded baseline')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Choose a fresh output directory')
    c = load_config(args.config)
    torch.set_num_threads(c['cpu_threads']); random.seed(42); np.random.seed(42); torch.manual_seed(42)
    a, x, y, free, audit, baseline = prepare(c, args.vout3_reference)
    target_reference = baseline.copy()
    if args.vout3_reference is not None:
        target_reference[1] = args.vout3_reference
    target_offset = (baseline-target_reference).astype(np.float32)
    split = a['split']
    indices = {s: np.flatnonzero(free & (split == s)) for s in ['train', 'validation', 'test']}
    train = indices['train']
    xm, xs = fit_standardizer(x[train]); ym, ys = target_offset, y[train].std(0)
    ys = np.maximum(ys, 1e-5)
    nx, ny = (x-xm)/xs, (y-ym)/ys
    model = FreeMotionLSTM()
    zero_context = torch.from_numpy(np.broadcast_to(-xm/xs, (1, x.shape[1], 4)).copy())
    def anchored(batch):
        return model(batch)-model(zero_context)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    generator = torch.Generator().manual_seed(42)
    loader = DataLoader(TensorDataset(torch.from_numpy(nx[train]), torch.from_numpy(ny[train])),
                        batch_size=64, shuffle=True, generator=generator)
    best, best_epoch, patience, history = float('inf'), 0, 0, []
    for epoch in range(1, args.epochs+1):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad(); loss = nn.functional.mse_loss(anchored(bx), by)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
        model.eval()
        with torch.inference_mode():
            scores = {s: float(nn.functional.mse_loss(anchored(torch.from_numpy(nx[ix])), torch.from_numpy(ny[ix])))
                      for s, ix in indices.items() if s != 'test'}
        history.append({'epoch': epoch, **scores})
        if scores['validation'] < best-1e-5:
            best, best_epoch, patience = scores['validation'], epoch, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        if epoch % 10 == 0:
            print(f'Epoch {epoch}: train={scores["train"]:.5f}, validation={scores["validation"]:.5f}', flush=True)
        if patience >= 25:
            break
    model.load_state_dict(state); model.eval()
    with torch.inference_mode():
        anchor = model(zero_context).numpy()[0]
        pred = np.concatenate([(model(torch.from_numpy(nx[i:i+128])).numpy()-anchor)*ys+ym for i in range(0, len(x), 128)])
    target_pred = pred.copy()
    # Keep the public prediction and diagnostic fields in physical delta units.
    physical_target = y-target_offset
    pred = target_pred-target_offset
    residual = physical_target-pred
    residual_scale = np.maximum(np.sqrt(np.mean(residual[train]**2, axis=0)), .01)
    anomaly_score = np.max(np.abs(residual)/residual_scale, axis=1)
    threshold = float(np.quantile(anomaly_score[indices['validation']], .99))
    args.output.mkdir(parents=True)
    dump_json(args.output/'dataset_manifest.json', {**audit,
        'training_runs': sorted(set(a['run'][free])), 'fit_scope': 'Only no-obstacle train block; validation selects epoch and threshold; test untouched',
        'free_motion_training_baseline_V': baseline.tolist(),
        'target_reference_V': target_reference.tolist(),
        'target_at_rest_V': target_offset.tolist(),
        'model_B_reference_V': c['shared_reference_V'],
        'target': 'Measured voltage minus target_reference_V; target_at_rest_V is retained when anchoring the zero-pressure/history state',
        'pressure_history': 'Causal sampled-grid EMA states at 5/30/120 s; past pressure context spans splits without accessing held-out voltage targets',
        'obstacle_evaluation': 'Original common-baseline assumption; obstacle runs lack independent unloaded references; placement labels are not instantaneous contact labels'})
    ck = {'schema_version': 1, 'kind': 'pressure_only_free_motion_lstm', 'state_dict': state,
          'hidden_size': 24, 'feature_order': FEATURES, 'sequence_length': x.shape[1], 'window_seconds': 4.,
          'sample_rate_hz': c['sample_rate_hz'], 'input_mean': xm.tolist(), 'input_scale': xs.tolist(),
          'target_mean': ym.tolist(), 'target_scale': ys.tolist(), 'residual_scale_V': residual_scale.tolist(),
          'zero_anchor_normalized': anchor.tolist(),
          'zero_anchor_definition': 'At all-zero pressure and pressure-memory history, the raw target equals target_at_rest_V; physical voltage change is zero. Anchored during fitting.',
          'anomaly_threshold': threshold, 'threshold_selection': '99th percentile of no-obstacle validation residual score',
          'training_baseline_V': baseline.tolist(), 'model_B_reference_V': c['shared_reference_V'],
          'target_reference_V': target_reference.tolist(), 'target_at_rest_V': target_offset.tolist(),
          'prediction_contract': 'predict_target returns V minus target_reference_V; predict subtracts target_at_rest_V to return physical change from unloaded baseline',
          'best_epoch': best_epoch, 'config': c,
          'dataset_manifest_sha256': sha256(args.output/'dataset_manifest.json'),
          'limitations': 'One no-obstacle recording, same-session temporal holdout only; unvalidated initial recovery states, heights, stiffnesses; mismatch is not proof of physical contact'}
    torch.save(ck, args.output/'model.pt')
    pd.DataFrame(history).to_csv(args.output/'history.csv', index=False)
    table = pd.DataFrame({k: a[k] for k in ['run','condition','split','start_ns','end_ns','pressure_bar']})
    for j, name in enumerate(['Vout2','Vout3']):
        table['measured_delta_'+name+'_V'] = physical_target[:,j]
        table['expected_delta_'+name+'_V'] = pred[:,j]
        table['measured_target_'+name+'_V'] = y[:,j]
        table['expected_target_'+name+'_V'] = target_pred[:,j]
        table['residual_'+name+'_V'] = residual[:,j]
    table['mismatch_score'], table['anomaly'] = anomaly_score, anomaly_score > threshold
    table['reference_assumption'] = 'same measured no-obstacle baseline for all training recordings'
    table.to_csv(args.output/'predictions.csv', index=False)
    np.savez_compressed(args.output/'replay_inputs.npz', X=x, target=physical_target,
                        training_target=y, free_mask=free, split=split)
    metrics = {}
    for s, ix in indices.items():
        metrics[s] = {'windows': len(ix), 'MAE_V': np.abs(residual[ix]).mean(0).tolist(),
                      'RMSE_V': np.sqrt(np.mean(residual[ix]**2, axis=0)).tolist(),
                      'mismatch_fraction': float(np.mean(anomaly_score[ix]>threshold))}
    metrics['placement_test_mismatch_fractions_NOT_contact_recall'] = {
        name: float(np.mean(anomaly_score[(a['condition']==name)&(split=='test')]>threshold))
        for name in np.unique(a['condition'])}
    metrics.update(best_epoch=best_epoch, threshold=threshold, residual_scale_V=residual_scale.tolist())
    dump_json(args.output/'metrics.json', metrics)
    estimator = FreeMotionModel(args.output/'model.pt')
    np.testing.assert_allclose(estimator.predict(x), pred, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(estimator.predict_target(x), target_pred, atol=1e-6, rtol=1e-5)
    plot_results(table, free, args.output)
    dump_json(args.output/'environment.json', {'torch': str(torch.__version__), 'seed':42,
        'source_code_sha256': {p.name: sha256(p) for p in [Path(__file__),Path(__file__).with_name('pressure_memory.py')]}})
    print(json.dumps(metrics, indent=2), flush=True)


def plot_results(frame, free, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    f = frame[free]
    t = (f.end_ns-f.end_ns.iloc[0])/1e9
    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    ax[0].step(t, f.pressure_bar, where='post', color='#059669'); ax[0].set_ylabel('Command (bar)')
    for j, name in enumerate(['Vout2','Vout3']):
        ax[j+1].plot(t,f['measured_delta_'+name+'_V'],label='Measured')
        ax[j+1].plot(t,f['expected_delta_'+name+'_V'],'--',label='Expected free motion')
        ax[j+1].set_ylabel(name+' change (V)'); ax[j+1].legend()
    for axis in ax:
        for s,col in [('validation','#fef3c7'),('test','#e0e7ff')]:
            tt=t[f.split==s]
            axis.axvspan(tt.min(),tt.max(),color=col,alpha=.45)
        axis.grid(alpha=.2)
    ax[-1].set_xlabel('Time since first evaluated window (s)')
    fig.suptitle('No-obstacle forward prediction · yellow: validation · blue: test\nPressure history only; no measured voltage supplied as a predictor input')
    fig.tight_layout(); fig.savefig(folder/'free_motion_prediction.png',dpi=150); plt.close(fig)
    fig, axes = plt.subplots(3,2,figsize=(13,9))
    for axis,(name,group) in zip(axes.flat,frame[frame.split=='test'].groupby('condition')):
        tt=(group.end_ns-group.end_ns.iloc[0])/1e9
        axis.plot(tt,group.residual_Vout2_V,label='Vout2 residual')
        axis.plot(tt,group.residual_Vout3_V,label='Vout3 residual')
        axis.axhline(0,color='black',lw=.7);axis.set_title(name.replace('obstacle_at_','').replace('_',' '))
        axis.set_ylabel('Residual (V)');axis.grid(alpha=.2)
    axes[0,0].legend(); fig.supxlabel('Seconds within held-out block')
    fig.suptitle('Held-out residuals · obstacle placement labels do not establish instantaneous contact\nCommon unloaded baseline assumed across old recordings')
    fig.tight_layout();fig.savefig(folder/'placement_residuals.png',dpi=150);plt.close(fig)


if __name__ == '__main__':
    main()
