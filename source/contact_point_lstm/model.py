"""Shared training/replay model, with masked position supervision."""

import torch
from torch import nn


class ObstacleLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=32, num_layers=1, dropout=0.1, position_min=0.):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, bidirectional=False,
                            dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.presence = nn.Linear(hidden_size, 1)
        self.position = nn.Linear(hidden_size, 1)
        self.position_min = float(position_min)
        if not 0 <= self.position_min < 1:
            raise ValueError('position_min must be in [0,1)')

    def forward(self, x):
        # Omitting h_0/c_0 explicitly resets recurrent state for every window.
        _, (hidden, _) = self.lstm(x)
        features = self.dropout(hidden[-1])
        position = torch.sigmoid(self.position(features).squeeze(-1))
        if self.position_min:
            position = self.position_min + (1 - self.position_min) * position
        return self.presence(features).squeeze(-1), position


def multitask_loss(logits, predicted_position, presence, position, config, pos_weight):
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits, presence, pos_weight=pos_weight)
    valid = presence > 0.5
    if valid.any():
        if config['position_loss'] == 'huber':
            regression = nn.functional.huber_loss(
                predicted_position[valid], position[valid], delta=config['huber_delta'])
        else:
            regression = nn.functional.mse_loss(predicted_position[valid], position[valid])
    else:
        # A differentiable zero; no artificial target for no-obstacle windows.
        regression = predicted_position.sum() * 0
    return bce + config['position_loss_weight'] * regression, bce, regression


def load_checkpoint(path, device='cpu'):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get('schema_version') != 1:
        raise ValueError('Unsupported checkpoint schema')
    c = checkpoint['config']
    model = ObstacleLSTM(len(checkpoint['feature_order']), c['hidden_size'],
                         c['num_layers'], c['dropout'], c.get('position_output_min', 0.)).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, checkpoint
