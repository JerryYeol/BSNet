# BSNet

A multi-branch spatiotemporal convolutional model for electroencephalography (EEG) decoding, combining a **graph Laplacian representation with a dual-branch bicone-log readout**. It supports electrode gain consistency training and T-session degree calibration for cross-session and cross-subject brain–computer interface classification tasks.

> The model implementation is provided in [BSNet.py](BSNet.py).

## 1. Model Architecture

The input EEG tensor has shape `(batch, n_chans, time)` and passes through the following stages:

1. **Multiscale spatial convolutions** — The spatial base size, `base_size`, is selected according to the electrode count: 2 for ≤64 electrodes, 3 for ≤128 electrodes, and 4 otherwise. Parallel `Conv2d` branches extract spatial features at different scales. Their outputs are concatenated and compressed to `spatial_merge` channels through a fusion convolution and `BatchNorm2d`.

2. **Multi-branch temporal convolutions** — Grouped `Conv2d` layers (`groups=spatial_merge`) use default kernel lengths of `[41, 51, 61]`. Each branch expands the channel count by `temporal_expansion`. The outputs are flattened into feature trajectories of shape `(batch, n_features, time)`.

3. **Feature graph construction** — Each feature trajectory represents one graph node. Edge weights are computed as `exp(-MSE distance / tau²)`. The graph Laplacian is `L = D - A`, and the positive definite graph matrix is `M = L + eps·I`.

4. **Bicone-log readout** — `_BiconeLog` uses **one symmetric eigendecomposition** to compute both matrix-logarithm branches, `log(M/(I+M))` and `-log(I+M)`. The branches undergo symmetric vectorization (`svec`) and concatenation.

5. **Linear classification head** — The `fc` layer outputs class logits. Its input dimension is `2 * n_features * (n_features + 1) / 2`.

Backpropagation uses **spectral divided differences**, avoiding explicit differentiation of eigenvectors. For repeated eigenvalues, the corresponding scalar derivative limits are used for numerical stability.

## 2. Dependencies and Installation

- Python ≥3.8
- PyTorch, including `torch.linalg.eigh` and `torch.autograd.Function`

The model file is self-contained and depends only on `math` and `torch`. Copy `BSNet.py` into your project and import the model:

```python
from BSNet import PivotMarginGraphBicone
```

## 3. Quick Start

```python
import torch
from BSNet import PivotMarginGraphBicone

x = torch.randn(1, 62, 1000)  # (batch, n_chans, time)
model = PivotMarginGraphBicone(n_chans=62, n_class=4)
y = model(x)

print(y.shape)  # torch.Size([1, 4])
```

**Note:** `n_chans` must match the number of electrodes in the input data.

## 4. Training

### Standard Supervised Training

For a model instantiated as `model`, use a standard supervised training loop:

```python
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = torch.nn.CrossEntropyLoss()

model.train()
for eeg, labels in train_loader:  # eeg: (B, n_chans, T)
    optimizer.zero_grad()
    loss = criterion(model(eeg), labels)
    loss.backward()
    optimizer.step()
```

### Consistency-Regularized Training

For the main model and its Consistent/Margin variants, use `training_loss`. It returns `(original_view_logits, combined_loss)`.

The method samples electrode-wise gains for each trial to construct an augmented view. The original and augmented views are processed together, sharing batch normalization statistics from the same forward pass.

```python
model = PivotMarginGraphBicone(n_chans=62, n_class=4)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = torch.nn.CrossEntropyLoss()

model.train()
for eeg, labels in train_loader:
    optimizer.zero_grad()
    logits, loss = model.training_loss(eeg, labels, criterion)
    loss.backward()
    optimizer.step()
```

### T-Session Degree Calibration

For cross-session transfer, fit node degree statistics using unlabeled T-session data before further training or fine-tuning:

```python
model.eval()
with torch.no_grad():
    model.fit_degree_calibration(t_batches)

model.train()
```

Here, `t_batches` can be any iterable yielding unlabeled EEG batches.

## 5. Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| `n_chans` | Required | Number of EEG electrodes; determines the spatial convolution structure |
| `n_class` | `4` | Number of classes |
| `spatial_expansion` | `240` | Spatial feature expansion width |
| `spatial_merge` | `32` | Number of channels after spatial fusion |
| `filters` | `[41, 51, 61]` | Temporal convolution kernel lengths |
| `temporal_expansion` | `2` | Temporal channel expansion factor |
| `gain_limit` | `1.1` | Maximum electrode gain augmentation factor; must be ≥1 |
| `graph_weight` | `1.0` | Graph consistency regularization weight; must be ≥0 |
| `margin_weight` | `0.25` | Margin consistency regularization weight; must be ≥0 |
| `degree_gamma` | `0.25` | Degree calibration strength; 0 disables calibration |
| `degree_delta` | `1e-3` | Positive smoothing term for the degree interquartile range (IQR) |

The graph construction parameters `graph_tau` (`1.0`) and `graph_eps` (`1e-3`) are module attributes and can be modified after model initialization.

## 6. Usage Notes

- Call `training_loss` in `model.train()` mode; otherwise, it raises a `RuntimeError`.
- Call `fit_degree_calibration` in `model.eval()` mode. The T-session data must not be empty.
- Input tensors must have shape `(batch, n_chans, time)`.
- Labels may be one-dimensional class indices or one-hot vectors, depending on the loss function.
- `_BiconeLog` relies on symmetric eigendecomposition. Float32 is recommended for training.

## 7. Smoke Test

```bash
python BSNet.py
# torch.Size([1, 4])
```

The file includes a `__main__` test using 62 electrodes, 1,000 time samples, and four classes.
