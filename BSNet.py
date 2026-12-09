# Author: Xingfu Wang at University of Chinese Academy of Sciences
# Contact Email: wangxingfu21[AT]mails[DOT]ucas[DOT]ac[DOT]cn

import math

import torch
import torch.nn as nn

class _BiconeLog(torch.autograd.Function):
    """Evaluate both bicone logarithms with one symmetric eigendecomposition."""

    @staticmethod
    def forward(ctx, matrix):
        values, vectors = torch.linalg.eigh(matrix)
        log_shifted = torch.log1p(values)
        spectra = torch.stack((values.log() - log_shifted, -log_shifted), dim=-2)
        ctx.save_for_backward(values, vectors)
        return (vectors.unsqueeze(-3) * spectra.unsqueeze(-2)) @ vectors.transpose(-1, -2).unsqueeze(-3)

    @staticmethod
    def backward(ctx, grad_output):
        values, vectors = ctx.saved_tensors
        row, col = values.unsqueeze(-1), values.unsqueeze(-2)
        lower, upper = torch.minimum(row, col), torch.maximum(row, col)
        gap = upper - lower
        equal = gap == 0
        denominator = gap.masked_fill(equal, 1)

        # Divided differences avoid differentiating eigenvectors. At repeated
        # eigenvalues their limits are the scalar derivatives of the two logs.
        first = torch.log1p(gap / (lower * (1 + upper))) / denominator
        second = -torch.log1p(gap / (1 + lower)) / denominator
        first = torch.where(equal, 1 / (lower * (1 + lower)), first)
        second = torch.where(equal, -1 / (1 + lower), second)
        slopes = torch.stack((first, second), dim=-3)

        basis = vectors.unsqueeze(-3)
        basis_t = basis.transpose(-1, -2)
        grad_output = 0.5 * (grad_output + grad_output.transpose(-1, -2))
        grad_in_basis = (slopes * (basis_t @ grad_output @ basis)).sum(dim=-3)
        grad_matrix = vectors @ grad_in_basis @ vectors.transpose(-1, -2)
        return 0.5 * (grad_matrix + grad_matrix.transpose(-1, -2))

class CSNet(nn.Module):
    """
    CSNet: Graph-Laplacian and bicone-log model with multi-branch spatial and temporal convolutions for brain-computer interfaces.

    Args:
        n_chans (int): Channel number of the input EEG data.
        n_class (int): Class number of the classification task.
        spatial_expansion (int): Controls the spatial expansion of the spatial feature map.
        spatial_merge (int): Controls the spatial shrinkage of the spatial feature map.
        filters (list): Temporal convolution kernel sizes.
        temporal_expansion (int): Controls the temporal depth of the temporal convolution.
    """

    def __init__(self, n_chans: int, n_class: int = 4, spatial_expansion: int = 240, spatial_merge: int = 32, filters: list = None,
                 temporal_expansion: int = 2):
        super().__init__()
        # Set default temporal convolution kernel sizes if not specified
        filters = filters or [41, 51, 61]

        # Assign base size for spatial feature extraction based on input channels
        base_size = 2 if n_chans <= 64 else (3 if n_chans <= 128 else 4)

        # Feature dimensions based on spatial expansion
        feature_dim = [(spatial_expansion // (n_chans - base_size ** i + 1), base_size ** i) for i in range(2, 6) if base_size ** i < n_chans]
        feature_dim.append((spatial_expansion, n_chans))
        # Spatial convolution layers
        self.spatial_convs = nn.ModuleList([nn.Sequential(
            nn.Conv2d(1, dim[0], kernel_size=(dim[1], 1))) for dim in feature_dim]
        )
        self.spatial_convs.append(nn.Sequential(
            nn.Conv2d(1, spatial_merge, kernel_size=(sum(dim[0] * (n_chans - dim[1] + 1) for dim in feature_dim), 1)),
            nn.BatchNorm2d(spatial_merge)
        ))

        # Temporal convolution layers
        self.temporal_convs = nn.ModuleList([nn.Sequential(
            nn.Conv2d(spatial_merge, temporal_expansion * spatial_merge, kernel_size=(1, size), padding=(0, size // 2), groups=spatial_merge),
            nn.BatchNorm2d(temporal_expansion * spatial_merge)) for size in filters
        ])

        n_features = len(filters) * temporal_expansion * spatial_merge
        rows, cols = torch.triu_indices(n_features, n_features)
        weights = torch.where(rows == cols, 1.0, 2.0 ** 0.5)
        self.register_buffer("_upper_rows", rows, persistent=False)
        self.register_buffer("_upper_cols", cols, persistent=False)
        self.register_buffer("_svec_weights", weights, persistent=False)
        self.graph_tau = 1.0
        self.graph_eps = 1e-3
        n_coordinates = n_features * (n_features + 1) // 2
        self.fc = nn.Linear(2 * n_coordinates, n_class)

    def _graph_edge_weights(self, scaled_distances):
        return torch.exp(-scaled_distances)

    def _graph_distances(self, features):
        # Nodes are feature trajectories. Use mean squared trajectory distance.
        return torch.cdist(features, features).square() / features.shape[-1]

    def _graph_laplacian(self, features):
        n_features = features.shape[-2]
        eye = torch.eye(n_features, device=features.device, dtype=features.dtype)
        distances = self._graph_distances(features)
        adjacency = self._graph_edge_weights(distances / self.graph_tau**2) * (1 - eye)
        adjacency = 0.5 * (adjacency + adjacency.transpose(-1, -2))
        degree = torch.diag_embed(adjacency.sum(dim=-1))
        return degree - adjacency

    def _graph_matrix(self, features):
        laplacian = self._graph_laplacian(features)
        eye = torch.eye(laplacian.shape[-1], device=laplacian.device, dtype=laplacian.dtype)
        return laplacian + self.graph_eps * eye

    def _svec(self, matrices):
        return matrices[..., self._upper_rows, self._upper_cols] * self._svec_weights

    def _matrix_features(self, features):
        return self._read_graph(self._graph_matrix(features))

    def _read_graph(self, matrix):
        branches = _BiconeLog.apply(matrix)
        return self._svec(branches).flatten(start_dim=1)

    def _temporal_features(self, input):
        batch_size, _, input_window_samples = input.shape
        input = input.unsqueeze(1)

        # Spatial feature extraction
        spatial_features = [conv(input).reshape(batch_size, -1, input_window_samples) for conv in self.spatial_convs[:-1]]
        Xs = torch.cat(spatial_features, 1).unsqueeze(1)
        Xs = self.spatial_convs[-1](Xs)

        # Temporal feature extraction
        Xt = torch.stack([conv(Xs) for conv in self.temporal_convs], dim=1)
        Xt = Xt.reshape(batch_size, -1, Xt.shape[-1])  # [batch_size, features, time]

        return Xt

    def forward(self, input):
        return self.fc(self._matrix_features(self._temporal_features(input)))

class CSNet_ScaledGraphBicone(CSNet):
    """Scale the graph Laplacian by node count before the bicone readout."""

    def _graph_laplacian(self, features):
        laplacian = super()._graph_laplacian(features)
        return laplacian / max(features.shape[-2] - 1, 1)

class CSNet_ConsistentGraphBicone(CSNet_ScaledGraphBicone):
    """Train on paired electrode gains with graph-matrix consistency."""

    def __init__(self, *args, gain_limit: float = 1.1, graph_weight: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        if not 1.0 <= gain_limit < float("inf"):
            raise ValueError("gain_limit must be finite and at least 1")
        if not 0.0 <= graph_weight < float("inf"):
            raise ValueError("graph_weight must be finite and nonnegative")
        self.gain_limit = gain_limit
        self.graph_weight = graph_weight

    def training_loss(self, eeg, labels, criterion):
        """Return clean logits and the combined loss for a training batch."""
        if not self.training:
            raise RuntimeError("Call model.train() before computing training_loss")

        # Sample one gain per trial and electrode, constant across time.
        log_gain = eeg.new_empty(eeg.shape[0], eeg.shape[1], 1).uniform_(-1, 1)
        gain = self.gain_limit ** log_gain
        paired_eeg = torch.cat((eeg, eeg * gain), dim=0)

        # Process both views together so BatchNorm uses the same statistics.
        graph = self._graph_matrix(self._temporal_features(paired_eeg))
        clean_logits, augmented_logits = self.fc(self._read_graph(graph)).chunk(2, dim=0)

        classification = 0.5 * (
            criterion(clean_logits, labels) + criterion(augmented_logits, labels)
        )
        regularizer = self._training_regularizer(graph, labels, clean_logits, augmented_logits)
        return clean_logits, classification + self.graph_weight * regularizer

    def _training_regularizer(self, graph, labels, clean_logits, augmented_logits):
        return self._graph_regularizer(graph, labels)

    def _graph_regularizer(self, graph, labels):
        clean_graph, augmented_graph = graph.chunk(2, dim=0)
        graph_distance = (clean_graph - augmented_graph).square().sum(dim=(-2, -1))
        return graph_distance.mean() / graph.shape[-1]

class CSNet_MarginGraphBicone(CSNet_ConsistentGraphBicone):
    """Preserve clean classification margins under paired electrode gain perturbations."""

    def __init__(self, *args, margin_weight: float = 0.25, **kwargs):
        super().__init__(*args, graph_weight=margin_weight, **kwargs)

    def _training_regularizer(self, graph, labels, clean_logits, augmented_logits):
        class_ids = labels if labels.ndim == 1 else labels.argmax(dim=-1)
        clean_logits = clean_logits.detach()
        clean_margin = self._classification_margin(clean_logits, class_ids)
        augmented_margin = self._classification_margin(augmented_logits, class_ids)

        # A clean prediction is an anchor only if it agrees with the label.
        correct = clean_logits.argmax(dim=-1) == class_ids
        errors = nn.functional.smooth_l1_loss(augmented_margin, clean_margin, reduction="none")
        return (errors * correct).sum() / correct.sum().clamp_min(1)

    @staticmethod
    def _classification_margin(logits, class_ids):
        true_scores = logits.gather(1, class_ids.unsqueeze(1)).squeeze(1)
        target_mask = nn.functional.one_hot(class_ids, logits.shape[-1]).bool()
        competing_scores = logits.masked_fill(target_mask, -torch.inf).logsumexp(dim=-1)
        return true_scores - competing_scores

class CSNet_PivotMarginGraphBicone(CSNet_MarginGraphBicone):
    """Learn a spectral pivot with optional T-session degree calibration."""

    def __init__(self, *args, degree_gamma: float = 0.25,
                 degree_delta: float = 1e-3, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0.0 <= degree_gamma < float("inf"):
            raise ValueError("degree_gamma must be finite and nonnegative")
        if not 0.0 < degree_delta < float("inf"):
            raise ValueError("degree_delta must be finite and positive")
        self.pivot_parameter = nn.Parameter(torch.zeros(()))
        self.degree_gamma = degree_gamma
        self.degree_delta = degree_delta
        n_features = int(self._upper_rows[-1]) + 1
        self.register_buffer("log_degree_median", torch.zeros(n_features))
        # Infinite IQR keeps the gate inactive until T-session fitting.
        self.register_buffer("log_degree_iqr", torch.full((n_features,), torch.inf))

    @staticmethod
    def _log_relative_degree(laplacian):
        degree = laplacian.diagonal(dim1=-2, dim2=-1)
        mean_degree = degree.mean(dim=-1, keepdim=True)
        relative_degree = degree / torch.where(mean_degree > 0, mean_degree, 1.0)
        # An edgeless graph has no relative degree differences.
        relative_degree = torch.where(mean_degree > 0, relative_degree, 1.0)
        return relative_degree.clamp_min(torch.finfo(degree.dtype).tiny).log()

    @torch.no_grad()
    def fit_degree_calibration(self, t_batches):
        """Fit from an iterable of clean, unlabeled T-session EEG batches."""
        if self.training:
            raise RuntimeError("Call model.eval() before fitting degree calibration")
        log_degrees = []
        for eeg in t_batches:
            if eeg.shape[0] == 0:
                continue
            eeg = eeg.to(self.pivot_parameter)
            laplacian = self._graph_laplacian(self._temporal_features(eeg))
            log_degrees.append(self._log_relative_degree(laplacian))
        if not log_degrees:
            raise ValueError("Degree calibration requires T-session trials")
        log_degrees = torch.cat(log_degrees, dim=0)
        if log_degrees.dtype in (torch.float16, torch.bfloat16):
            log_degrees = log_degrees.float()
        if not torch.isfinite(log_degrees).all():
            raise ValueError("T-session log-relative degrees must be finite")
        quantiles = log_degrees.new_tensor([0.25, 0.5, 0.75])
        q1, median, q3 = torch.quantile(log_degrees, quantiles, dim=0)
        self.log_degree_median.copy_(median)
        self.log_degree_iqr.copy_(q3 - q1)

    def _graph_matrix(self, features):
        if self.training or getattr(self, "degree_gamma", 0.0) == 0.0:
            return super()._graph_matrix(features)
        laplacian = self._graph_laplacian(features)
        log_degree = self._log_relative_degree(laplacian)
        z = (log_degree - self.log_degree_median) / (
            self.log_degree_iqr + self.degree_delta
        )
        b = (z - z.clamp(-1, 1)).clamp(-1, 1)
        scale = (-0.5 * self.degree_gamma * b).exp().to(laplacian.dtype)
        calibrated = scale.unsqueeze(-1) * laplacian * scale.unsqueeze(-2)
        eye = torch.eye(laplacian.shape[-1], device=laplacian.device, dtype=laplacian.dtype)
        return calibrated + self.graph_eps * eye

    def _read_graph(self, matrix):
        log_pivot = math.log(4.0) * self.pivot_parameter.tanh()
        pivot = log_pivot.exp()
        lower, upper = _BiconeLog.apply(matrix / pivot).unbind(dim=1)

        # Center the lower branch so lower - upper is log(matrix)
        # at every pivot, not just at initialization.
        eye = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
        lower = lower + log_pivot * eye
        return self._svec(torch.stack((lower, upper), dim=1)).flatten(start_dim=1)

class CSNet_GraphLog(CSNet_ConsistentGraphBicone):
    """Single graph-Log readout + linear head (no bicone), for the readout
    ablation. Inherits the gain-augmented training loss."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        n_features = int(self._upper_rows[-1]) + 1
        n_coordinates = n_features * (n_features + 1) // 2
        self.fc = nn.Linear(n_coordinates, self.fc.out_features)

    def _read_graph(self, matrix):
        branches = _BiconeLog.apply(matrix).unbind(dim=1)
        lower, upper = branches
        return self._svec(lower - upper).flatten(start_dim=1)   # = log(matrix)


class CSNet_GraphLogMLP(CSNet_GraphLog):
    """Single graph-Log + MLP head with a parameter budget comparable to the
    bicone linear head (hidden dim h chosen so 18528*h + h*2 ~= 37056*2)."""

    def __init__(self, *args, hidden: int = 4, **kwargs):
        super().__init__(*args, **kwargs)
        n_in = self.fc.in_features
        n_out = self.fc.out_features
        self.mlp = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_out),
        )
        self.fc = self.mlp

    def forward(self, input):
        return self.fc(self._matrix_features(self._temporal_features(input)))


class CSNet_FixedRhoBicone(CSNet_MarginGraphBicone):
    """Bicone readout with the pivot fixed at rho = 1 (no learned transition
    scale), for the readout ablation."""

    def _read_graph(self, matrix):
        branches = _BiconeLog.apply(matrix).unbind(dim=1)
        return self._svec(torch.stack(branches, dim=1)).flatten(start_dim=1)


class CSNet_GraphLogMargin(CSNet_MarginGraphBicone):
    """Single graph-Log readout + linear head (no bicone) trained with BOTH
    consistency constraints: graph-matrix distance and classification-margin
    preservation under paired electrode gains, for the consistency ablation.
    The single graph_weight scales the sum of the two regularizers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        n_features = int(self._upper_rows[-1]) + 1
        n_coordinates = n_features * (n_features + 1) // 2
        self.fc = nn.Linear(n_coordinates, self.fc.out_features)

    def _read_graph(self, matrix):
        branches = _BiconeLog.apply(matrix).unbind(dim=1)
        lower, upper = branches
        return self._svec(lower - upper).flatten(start_dim=1)   # = log(matrix)

    def _training_regularizer(self, graph, labels, clean_logits, augmented_logits):
        graph_term = self._graph_regularizer(graph, labels)
        margin_term = super()._training_regularizer(
            graph, labels, clean_logits, augmented_logits)
        return graph_term + margin_term


if __name__ == '__main__':
    x = torch.randn(1, 62, 1000)  # batch_size, n_chans, input_window_samples
    model = CSNet_PivotMarginGraphBicone(n_chans=62, n_class=4)
    y = model(x)
    print(y.shape)
