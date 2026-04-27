from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def get_torch_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BahdanauAttentionTorch(nn.Module):
    def __init__(self, input_dim: int, units: int) -> None:
        super().__init__()
        self.W1 = nn.Linear(input_dim, units)
        self.W2 = nn.Linear(input_dim, units)
        self.V = nn.Linear(units, 1)

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        query = values[:, -1:, :]
        score = self.V(torch.tanh(self.W1(values) + self.W2(query)))
        weights = torch.softmax(score, dim=1)
        context = torch.sum(weights * values, dim=1)
        return context, weights


class DualOutputLSTMTorch(nn.Module):
    def __init__(self, input_size: int, use_attention: bool = False) -> None:
        super().__init__()
        self.use_attention = use_attention
        self.lstm_encoder = nn.LSTM(input_size=input_size, hidden_size=128, batch_first=True)
        self.lstm_context = nn.LSTM(input_size=128, hidden_size=64, batch_first=True)
        self.attention = BahdanauAttentionTorch(64, 64) if use_attention else None
        self.dense_projection = nn.Linear(64, 32)
        self.dropout = nn.Dropout(0.3)
        self.rul_head = nn.Linear(32, 1)
        self.failure_head = nn.Linear(32, 1)

    def forward(self, inputs: torch.Tensor, return_attention: bool = False) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        encoded, _ = self.lstm_encoder(inputs)
        contextual, _ = self.lstm_context(encoded)

        if self.use_attention and self.attention is not None:
            context, attention_weights = self.attention(contextual)
        else:
            context = contextual[:, -1, :]
            attention_weights = None

        features = torch.relu(self.dense_projection(context))
        features = self.dropout(features)
        rul_output = self.rul_head(features).squeeze(-1)
        failure_logits = self.failure_head(features).squeeze(-1)

        if return_attention:
            return rul_output, failure_logits, attention_weights
        return rul_output, failure_logits


class RULRegressorTorch(nn.Module):
    def __init__(self, input_size: int, architecture: str = "cnn_lstm") -> None:
        super().__init__()
        self.architecture = architecture
        if architecture == "cnn_lstm":
            self.conv1 = nn.Conv1d(input_size, 64, kernel_size=5, padding=2)
            self.conv1_bn = nn.BatchNorm1d(64)
            self.conv2 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
            self.conv2_bn = nn.BatchNorm1d(64)
            self.rul_lstm_1 = nn.LSTM(input_size=64, hidden_size=96, batch_first=True)
            self.rul_lstm_2 = nn.LSTM(input_size=96, hidden_size=48, batch_first=True)
            projection_size = 48
        else:
            self.rul_lstm_1 = nn.LSTM(input_size=input_size, hidden_size=128, batch_first=True)
            self.rul_lstm_2 = nn.LSTM(input_size=128, hidden_size=64, batch_first=True)
            projection_size = 64
        self.rul_dense_1 = nn.Linear(projection_size, 64)
        self.rul_dropout = nn.Dropout(0.25)
        self.rul_dense_2 = nn.Linear(64, 32)
        self.output = nn.Linear(32, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.architecture == "cnn_lstm":
            x = inputs.transpose(1, 2)
            x = torch.relu(self.conv1_bn(self.conv1(x)))
            x = torch.relu(self.conv2_bn(self.conv2(x)))
            x = x.transpose(1, 2)
            x, _ = self.rul_lstm_1(x)
            x, _ = self.rul_lstm_2(x)
            x = x[:, -1, :]
        else:
            x, _ = self.rul_lstm_1(inputs)
            x, _ = self.rul_lstm_2(x)
            x = x[:, -1, :]

        x = torch.relu(self.rul_dense_1(x))
        x = self.rul_dropout(x)
        x = torch.relu(self.rul_dense_2(x))
        return self.output(x).squeeze(-1)


class SequenceAutoencoderTorch(nn.Module):
    def __init__(self, input_size: int, latent_size: int = 64) -> None:
        super().__init__()
        self.encoder = nn.LSTM(input_size=input_size, hidden_size=128, batch_first=True)
        self.bottleneck = nn.Linear(128, latent_size)
        self.decoder_seed = nn.Linear(latent_size, 128)
        self.decoder = nn.LSTM(input_size=128, hidden_size=128, batch_first=True)
        self.output = nn.Linear(128, input_size)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        encoded, _ = self.encoder(inputs)
        latent = torch.tanh(self.bottleneck(encoded[:, -1, :]))
        repeated = self.decoder_seed(latent).unsqueeze(1).repeat(1, inputs.shape[1], 1)
        decoded, _ = self.decoder(repeated)
        return self.output(decoded)


@dataclass
class TorchTrainingHistory:
    history: dict[str, list[float]]


class TorchModelAdapter:
    def __init__(self, model: nn.Module, task: str, device: torch.device | None = None) -> None:
        self.framework = "torch"
        self.model = model
        self.task = task
        self.device = device or get_torch_device()
        self.model.to(self.device)
        self.model.eval()

    def _predict_arrays(self, batch: np.ndarray, training: bool = False, return_attention: bool = False) -> Any:
        array = np.asarray(batch, dtype=np.float32)
        loader = DataLoader(TensorDataset(torch.from_numpy(array)), batch_size=512, shuffle=False)
        rul_outputs: list[np.ndarray] = []
        failure_outputs: list[np.ndarray] = []
        attention_outputs: list[np.ndarray] = []

        if training:
            self.model.train()
        else:
            self.model.eval()

        with torch.no_grad():
            for (inputs,) in loader:
                inputs = inputs.to(self.device)
                if self.task == "dual":
                    if return_attention:
                        rul_batch, failure_logits, attention_weights = self.model(inputs, return_attention=True)
                    else:
                        rul_batch, failure_logits = self.model(inputs)
                        attention_weights = None
                    failure_batch = torch.sigmoid(failure_logits)
                    rul_outputs.append(rul_batch.detach().cpu().numpy())
                    failure_outputs.append(failure_batch.detach().cpu().numpy())
                    if return_attention and attention_weights is not None:
                        attention_outputs.append(attention_weights.detach().cpu().numpy())
                else:
                    rul_batch = self.model(inputs)
                    rul_outputs.append(rul_batch.detach().cpu().numpy())

        self.model.eval()

        if self.task == "dual":
            rul = np.concatenate(rul_outputs, axis=0).reshape(-1, 1)
            failure = np.concatenate(failure_outputs, axis=0).reshape(-1, 1)
            if return_attention:
                attention = np.concatenate(attention_outputs, axis=0) if attention_outputs else np.empty((0, 0, 0))
                return rul, failure, attention
            return rul, failure

        rul = np.concatenate(rul_outputs, axis=0).reshape(-1, 1)
        return rul

    def predict(self, batch: np.ndarray, verbose: int = 0) -> Any:
        _ = verbose
        outputs = self._predict_arrays(batch, training=False)
        if self.task == "dual":
            return [outputs[0], outputs[1]]
        return outputs

    def stochastic_predict(self, batch: np.ndarray, samples: int = 20) -> dict[str, np.ndarray]:
        if self.task == "dual":
            rul_samples: list[np.ndarray] = []
            failure_samples: list[np.ndarray] = []
            for _ in range(samples):
                rul, failure = self._predict_arrays(batch, training=True)
                rul_samples.append(rul.reshape(-1))
                failure_samples.append(failure.reshape(-1))
            return {
                "rul": np.stack(rul_samples, axis=0),
                "failure": np.stack(failure_samples, axis=0),
            }

        rul_samples = []
        for _ in range(samples):
            rul = self._predict_arrays(batch, training=True)
            rul_samples.append(rul.reshape(-1))
        return {"rul": np.stack(rul_samples, axis=0)}

    def get_attention_weights(self, batch: np.ndarray) -> np.ndarray:
        if self.task != "dual":
            raise ValueError("Attention weights are only available for the dual-output model.")
        _, _, attention = self._predict_arrays(batch, training=False, return_attention=True)
        return np.asarray(attention)


def build_dual_output_lstm_torch(input_shape: tuple[int, int], use_attention: bool = False) -> DualOutputLSTMTorch:
    return DualOutputLSTMTorch(input_size=input_shape[1], use_attention=use_attention)


def build_rul_regressor_torch(input_shape: tuple[int, int], architecture: str = "cnn_lstm") -> RULRegressorTorch:
    return RULRegressorTorch(input_size=input_shape[1], architecture=architecture)


def build_sequence_autoencoder_torch(input_shape: tuple[int, int], latent_size: int = 64) -> SequenceAutoencoderTorch:
    return SequenceAutoencoderTorch(input_size=input_shape[1], latent_size=latent_size)


def _make_loader(
    features: np.ndarray,
    rul_targets: np.ndarray,
    failure_targets: np.ndarray | None = None,
    batch_size: int = 64,
    shuffle: bool = True,
) -> DataLoader:
    feature_tensor = torch.from_numpy(np.asarray(features, dtype=np.float32))
    rul_tensor = torch.from_numpy(np.asarray(rul_targets, dtype=np.float32))
    if failure_targets is not None:
        failure_tensor = torch.from_numpy(np.asarray(failure_targets, dtype=np.float32))
        dataset = TensorDataset(feature_tensor, rul_tensor, failure_tensor)
    else:
        dataset = TensorDataset(feature_tensor, rul_tensor)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=torch.cuda.is_available(),
    )


def reconstruction_errors(model: nn.Module, features: np.ndarray, batch_size: int = 256) -> np.ndarray:
    device = get_torch_device()
    model.to(device)
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(np.asarray(features, dtype=np.float32))),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )
    errors: list[np.ndarray] = []
    with torch.no_grad():
        for (inputs,) in loader:
            inputs = inputs.to(device, non_blocking=True)
            reconstructed = model(inputs)
            batch_errors = torch.mean((reconstructed - inputs) ** 2, dim=(1, 2))
            errors.append(batch_errors.detach().cpu().numpy())
    return np.concatenate(errors, axis=0)


def train_dual_output_model_torch(
    model: DualOutputLSTMTorch,
    X_train: np.ndarray,
    y_train_rul: np.ndarray,
    y_train_failure: np.ndarray,
    validation_data: tuple[np.ndarray, list[np.ndarray]] | None = None,
    epochs: int = 50,
    batch_size: int = 64,
    verbose: int = 1,
    failure_positive_weight: float | None = None,
    rul_loss_weight: float = 1.0,
    failure_loss_weight: float = 1.0,
    regression_loss: str = "huber",
) -> TorchTrainingHistory:
    device = get_torch_device()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5)
    if regression_loss == "mse":
        regression_criterion = nn.MSELoss()
    else:
        regression_criterion = nn.HuberLoss()
    pos_weight = None
    if failure_positive_weight is not None and failure_positive_weight > 1.0:
        pos_weight = torch.tensor([failure_positive_weight], device=device)
    classification_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    if validation_data is None:
        raise ValueError("validation_data is required for the PyTorch training path.")

    X_val, val_targets = validation_data
    y_val_rul = np.asarray(val_targets[0], dtype=np.float32)
    y_val_failure = np.asarray(val_targets[1], dtype=np.float32)

    train_loader = _make_loader(X_train, y_train_rul, y_train_failure, batch_size=batch_size, shuffle=True)
    val_loader = _make_loader(X_val, y_val_rul, y_val_failure, batch_size=batch_size, shuffle=False)

    history: dict[str, list[float]] = {
        "loss": [],
        "val_loss": [],
        "rul_loss": [],
        "val_rul_loss": [],
        "failure_loss": [],
        "val_failure_loss": [],
    }
    best_state: dict[str, torch.Tensor] | None = None
    best_val_loss = float("inf")
    patience = 5
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_rul_loss = 0.0
        train_failure_loss = 0.0
        train_count = 0

        for features, rul_targets, failure_targets in train_loader:
            features = features.to(device, non_blocking=True)
            rul_targets = rul_targets.to(device, non_blocking=True)
            failure_targets = failure_targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            rul_pred, failure_logits = model(features)
            rul_loss = regression_criterion(rul_pred, rul_targets)
            failure_loss = classification_criterion(failure_logits, failure_targets)
            total_loss = (rul_loss_weight * rul_loss) + (failure_loss_weight * failure_loss)
            total_loss.backward()
            optimizer.step()

            batch_size_actual = int(features.shape[0])
            train_loss += float(total_loss.item()) * batch_size_actual
            train_rul_loss += float(rul_loss.item()) * batch_size_actual
            train_failure_loss += float(failure_loss.item()) * batch_size_actual
            train_count += batch_size_actual

        model.eval()
        val_loss = 0.0
        val_rul_loss = 0.0
        val_failure_loss = 0.0
        val_count = 0
        with torch.no_grad():
            for features, rul_targets, failure_targets in val_loader:
                features = features.to(device, non_blocking=True)
                rul_targets = rul_targets.to(device, non_blocking=True)
                failure_targets = failure_targets.to(device, non_blocking=True)
                rul_pred, failure_logits = model(features)
                rul_loss = regression_criterion(rul_pred, rul_targets)
                failure_loss = classification_criterion(failure_logits, failure_targets)
                total_loss = (rul_loss_weight * rul_loss) + (failure_loss_weight * failure_loss)

                batch_size_actual = int(features.shape[0])
                val_loss += float(total_loss.item()) * batch_size_actual
                val_rul_loss += float(rul_loss.item()) * batch_size_actual
                val_failure_loss += float(failure_loss.item()) * batch_size_actual
                val_count += batch_size_actual

        epoch_train_loss = train_loss / max(train_count, 1)
        epoch_train_rul_loss = train_rul_loss / max(train_count, 1)
        epoch_train_failure_loss = train_failure_loss / max(train_count, 1)
        epoch_val_loss = val_loss / max(val_count, 1)
        epoch_val_rul_loss = val_rul_loss / max(val_count, 1)
        epoch_val_failure_loss = val_failure_loss / max(val_count, 1)

        history["loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["rul_loss"].append(epoch_train_rul_loss)
        history["val_rul_loss"].append(epoch_val_rul_loss)
        history["failure_loss"].append(epoch_train_failure_loss)
        history["val_failure_loss"].append(epoch_val_failure_loss)

        scheduler.step(epoch_val_loss)

        if verbose:
            print(
                f"epoch {epoch + 1}/{epochs} "
                f"loss={epoch_train_loss:.4f} val_loss={epoch_val_loss:.4f} "
                f"rul_loss={epoch_train_rul_loss:.4f} failure_loss={epoch_train_failure_loss:.4f}"
            )

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    return TorchTrainingHistory(history=history)


def train_sequence_autoencoder_torch(
    model: SequenceAutoencoderTorch,
    X_train: np.ndarray,
    validation_data: np.ndarray | None = None,
    epochs: int = 30,
    batch_size: int = 128,
    verbose: int = 1,
) -> TorchTrainingHistory:
    if validation_data is None:
        raise ValueError("validation_data is required for the digital twin training path.")

    device = get_torch_device()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5)
    criterion = nn.MSELoss()

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(np.asarray(X_train, dtype=np.float32))),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(np.asarray(validation_data, dtype=np.float32))),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )

    history: dict[str, list[float]] = {"loss": [], "val_loss": []}
    best_state: dict[str, torch.Tensor] | None = None
    best_val_loss = float("inf")
    patience = 5
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_count = 0
        for (inputs,) in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            reconstructed = model(inputs)
            loss = criterion(reconstructed, inputs)
            loss.backward()
            optimizer.step()

            batch_size_actual = int(inputs.shape[0])
            train_loss += float(loss.item()) * batch_size_actual
            train_count += batch_size_actual

        model.eval()
        val_loss = 0.0
        val_count = 0
        with torch.no_grad():
            for (inputs,) in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                reconstructed = model(inputs)
                loss = criterion(reconstructed, inputs)
                batch_size_actual = int(inputs.shape[0])
                val_loss += float(loss.item()) * batch_size_actual
                val_count += batch_size_actual

        epoch_train_loss = train_loss / max(train_count, 1)
        epoch_val_loss = val_loss / max(val_count, 1)
        history["loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        scheduler.step(epoch_val_loss)

        if verbose:
            print(f"epoch {epoch + 1}/{epochs} loss={epoch_train_loss:.4f} val_loss={epoch_val_loss:.4f}")

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    return TorchTrainingHistory(history=history)


def train_rul_regressor_torch(
    model: RULRegressorTorch,
    X_train: np.ndarray,
    y_train_rul: np.ndarray,
    validation_data: tuple[np.ndarray, np.ndarray] | None = None,
    epochs: int = 50,
    batch_size: int = 64,
    verbose: int = 1,
) -> TorchTrainingHistory:
    if validation_data is None:
        raise ValueError("validation_data is required for the PyTorch training path.")

    device = get_torch_device()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5)
    criterion = nn.HuberLoss()

    X_val, y_val_rul = validation_data
    train_loader = _make_loader(X_train, y_train_rul, batch_size=batch_size, shuffle=True)
    val_loader = _make_loader(X_val, y_val_rul, batch_size=batch_size, shuffle=False)

    history: dict[str, list[float]] = {"loss": [], "val_loss": []}
    best_state: dict[str, torch.Tensor] | None = None
    best_val_loss = float("inf")
    patience = 5
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_count = 0

        for features, rul_targets in train_loader:
            features = features.to(device, non_blocking=True)
            rul_targets = rul_targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            rul_pred = model(features)
            loss = criterion(rul_pred, rul_targets)
            loss.backward()
            optimizer.step()

            batch_size_actual = int(features.shape[0])
            train_loss += float(loss.item()) * batch_size_actual
            train_count += batch_size_actual

        model.eval()
        val_loss = 0.0
        val_count = 0
        with torch.no_grad():
            for features, rul_targets in val_loader:
                features = features.to(device, non_blocking=True)
                rul_targets = rul_targets.to(device, non_blocking=True)
                loss = criterion(model(features), rul_targets)
                batch_size_actual = int(features.shape[0])
                val_loss += float(loss.item()) * batch_size_actual
                val_count += batch_size_actual

        epoch_train_loss = train_loss / max(train_count, 1)
        epoch_val_loss = val_loss / max(val_count, 1)
        history["loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        scheduler.step(epoch_val_loss)

        if verbose:
            print(f"epoch {epoch + 1}/{epochs} loss={epoch_train_loss:.4f} val_loss={epoch_val_loss:.4f}")

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    return TorchTrainingHistory(history=history)


def save_torch_checkpoint(model: nn.Module, destination: str | Path, payload: dict[str, Any]) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)
    return destination


def save_dual_output_artifact(
    model: DualOutputLSTMTorch,
    destination: str | Path,
    input_shape: tuple[int, int],
    use_attention: bool,
) -> Path:
    payload = {
        "task": "dual",
        "state_dict": model.state_dict(),
        "architecture": {
            "input_shape": list(input_shape),
            "use_attention": use_attention,
        },
    }
    return save_torch_checkpoint(model, destination, payload)


def save_rul_artifact(
    model: RULRegressorTorch,
    destination: str | Path,
    input_shape: tuple[int, int],
    architecture: str,
) -> Path:
    payload = {
        "task": "rul",
        "state_dict": model.state_dict(),
        "architecture": {
            "input_shape": list(input_shape),
            "architecture": architecture,
        },
    }
    return save_torch_checkpoint(model, destination, payload)


def save_digital_twin_artifact(
    model: SequenceAutoencoderTorch,
    destination: str | Path,
    input_shape: tuple[int, int],
    latent_size: int,
) -> Path:
    payload = {
        "task": "digital_twin",
        "state_dict": model.state_dict(),
        "architecture": {
            "input_shape": list(input_shape),
            "latent_size": latent_size,
        },
    }
    return save_torch_checkpoint(model, destination, payload)


def load_torch_dual_output_model(source: str | Path) -> TorchModelAdapter:
    checkpoint = torch.load(Path(source), map_location="cpu")
    architecture = checkpoint.get("architecture", {})
    input_shape = tuple(architecture["input_shape"])
    model = build_dual_output_lstm_torch(input_shape, use_attention=bool(architecture.get("use_attention", False)))
    model.load_state_dict(checkpoint["state_dict"])
    return TorchModelAdapter(model, task="dual")


def load_torch_rul_model(source: str | Path) -> TorchModelAdapter:
    checkpoint = torch.load(Path(source), map_location="cpu")
    architecture = checkpoint.get("architecture", {})
    input_shape = tuple(architecture["input_shape"])
    model = build_rul_regressor_torch(input_shape, architecture=str(architecture.get("architecture", "cnn_lstm")))
    model.load_state_dict(checkpoint["state_dict"])
    return TorchModelAdapter(model, task="rul")


def load_torch_digital_twin_model(source: str | Path) -> SequenceAutoencoderTorch:
    checkpoint = torch.load(Path(source), map_location="cpu")
    architecture = checkpoint.get("architecture", {})
    input_shape = tuple(architecture["input_shape"])
    latent_size = int(architecture.get("latent_size", 64))
    model = build_sequence_autoencoder_torch(input_shape, latent_size=latent_size)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(get_torch_device())
    model.eval()
    return model
