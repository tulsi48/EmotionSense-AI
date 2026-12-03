
import os
import json
import random
import time
import numpy as np
import torch
import torch.nn as nn

from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from data_pipeline import (
    train_loader,
    dev_loader,
    train_metadata,
    num_speakers,
    num_classes,
    emotion2id,
    speaker2id
)

from model import SpeakerAwareGRU


# ==================================================
# 1. TRAINING CONFIGURATION
# ==================================================

SEED = 42

EPOCHS = 30
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

PATIENCE = 5
GRAD_CLIP = 1.0

TEXT_DIM = 768
SPEAKER_DIM = 32
HIDDEN_DIM = 128
NUM_LAYERS = 1
DROPOUT = 0.3

EMOTION_PAD_ID = -100


# ==================================================
# 2. REPRODUCIBILITY
# ==================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==================================================
# 3. DIRECTORY SETUP
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

CHECKPOINT_DIR = os.path.join(
    BASE_DIR, "checkpoints"
)

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    CHECKPOINT_DIR, "best_model.pth"
)

HISTORY_PATH = os.path.join(
    CHECKPOINT_DIR, "training_history.json"
)


# ==================================================
# 4. DEVICE SELECTION
# ==================================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("\nUsing device:", device)


# ==================================================
# 5. CALCULATE CLASS WEIGHTS
# ==================================================

def calculate_class_weights():

    labels = train_metadata["Emotion_ID"].to_numpy()

    class_counts = np.bincount(
        labels,
        minlength=num_classes
    )

    if np.any(class_counts == 0):
        raise ValueError(
            "At least one emotion class has no training samples"
        )

    total_samples = len(labels)

    # Balanced class weights
    weights = total_samples / (
        num_classes * class_counts
    )

    print("\n========== CLASS DISTRIBUTION ==========")

    for emotion, idx in sorted(
        emotion2id.items(),
        key=lambda item: item[1]
    ):

        print(
            f"{emotion:10s} | "
            f"Count: {class_counts[idx]:5d} | "
            f"Weight: {weights[idx]:.4f}"
        )

    return torch.tensor(
        weights,
        dtype=torch.float32
    ).to(device)


class_weights = calculate_class_weights()


# ==================================================
# 6. INITIALIZE MODEL
# ==================================================

model_config = {
    "num_speakers": num_speakers,
    "num_classes": num_classes,
    "text_dim": TEXT_DIM,
    "speaker_dim": SPEAKER_DIM,
    "hidden_dim": HIDDEN_DIM,
    "num_layers": NUM_LAYERS,
    "dropout": DROPOUT
}

model = SpeakerAwareGRU(
    **model_config
).to(device)

print("\n========== MODEL ==========")

print(model)


# ==================================================
# 7. LOSS FUNCTION
# ==================================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights,
    ignore_index=EMOTION_PAD_ID
)


# ==================================================
# 8. OPTIMIZER
# ==================================================

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# ==================================================
# 9. LEARNING RATE SCHEDULER
# ==================================================

scheduler = ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)


# ==================================================
# 10. EVALUATION METRICS
# ==================================================

def calculate_metrics(labels, predictions):

    accuracy = accuracy_score(
        labels,
        predictions
    )

    macro_f1 = f1_score(
        labels,
        predictions,
        labels=list(range(num_classes)),
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        labels,
        predictions,
        labels=list(range(num_classes)),
        average="weighted",
        zero_division=0
    )

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1)
    }


# ==================================================
# 11. TRAINING FUNCTION
# ==================================================

def train_one_epoch(model, loader):

    model.train()

    total_loss = 0.0
    total_weight = 0.0

    all_predictions = []
    all_labels = []

    progress_bar = tqdm(
        loader,
        desc="Training",
        leave=False
    )

    for batch in progress_bar:

        # Move tensors to device
        text_features = batch[
            "text_features"
        ].to(device)

        speaker_ids = batch[
            "speaker_ids"
        ].to(device)

        emotion_ids = batch[
            "emotion_ids"
        ].to(device)

        lengths = batch["lengths"]

        mask = batch["mask"].to(device)

        # Reset previous gradients
        optimizer.zero_grad()

        # Forward propagation
        logits = model(
            text_features,
            speaker_ids,
            lengths
        )

        # Select only real utterances
        valid_logits = logits[mask]
        valid_labels = emotion_ids[mask]

        # Calculate weighted loss
        loss = criterion(
            valid_logits,
            valid_labels
        )

        # Check numerical stability
        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite training loss detected"
            )

        # Backward propagation
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRAD_CLIP
        )

        # Update model weights
        optimizer.step()

        # Accumulate weighted loss correctly
        batch_weight = class_weights[
            valid_labels
        ].sum().item()

        total_loss += loss.item() * batch_weight
        total_weight += batch_weight

        # Generate predictions
        predictions = torch.argmax(
            valid_logits.detach(),
            dim=-1
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            valid_labels.cpu().tolist()
        )

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    # Calculate epoch metrics
    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    metrics["loss"] = (
        total_loss / total_weight
    )

    return metrics


# ==================================================
# 12. VALIDATION FUNCTION
# ==================================================

def validate(model, loader):

    model.eval()

    total_loss = 0.0
    total_weight = 0.0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for batch in tqdm(
            loader,
            desc="Validation",
            leave=False
        ):

            text_features = batch[
                "text_features"
            ].to(device)

            speaker_ids = batch[
                "speaker_ids"
            ].to(device)

            emotion_ids = batch[
                "emotion_ids"
            ].to(device)

            lengths = batch["lengths"]

            mask = batch["mask"].to(device)

            # Forward propagation
            logits = model(
                text_features,
                speaker_ids,
                lengths
            )

            # Remove padded positions
            valid_logits = logits[mask]
            valid_labels = emotion_ids[mask]

            # Calculate validation loss
            loss = criterion(
                valid_logits,
                valid_labels
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite validation loss detected"
                )

            batch_weight = class_weights[
                valid_labels
            ].sum().item()

            total_loss += loss.item() * batch_weight
            total_weight += batch_weight

            # Generate predictions
            predictions = torch.argmax(
                valid_logits,
                dim=-1
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                valid_labels.cpu().tolist()
            )

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    metrics["loss"] = (
        total_loss / total_weight
    )

    return metrics


# ==================================================
# 13. SAVE MODEL CHECKPOINT
# ==================================================

def save_checkpoint(epoch, val_metrics):

    checkpoint = {

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scheduler_state_dict":
            scheduler.state_dict(),

        "model_config": model_config,

        "emotion2id": emotion2id,

        "speaker2id": speaker2id,

        "validation_metrics": val_metrics,

        "class_weights":
            class_weights.detach().cpu()
    }

    torch.save(
        checkpoint,
        MODEL_PATH
    )


# ==================================================
# 14. MAIN TRAINING LOOP
# ==================================================

def train():

    best_f1 = -float("inf")
    best_epoch = 0
    patience_counter = 0

    history = []

    start_time = time.time()

    print("\n========== TRAINING STARTED ==========")

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.time()

        current_lr = optimizer.param_groups[0]["lr"]

        # Training
        train_metrics = train_one_epoch(
            model,
            train_loader
        )

        # Validation
        val_metrics = validate(
            model,
            dev_loader
        )

        # Update learning rate
        scheduler.step(
            val_metrics["weighted_f1"]
        )

        epoch_time = time.time() - epoch_start

        # Store epoch history
        epoch_history = {

            "epoch": epoch,

            "learning_rate": current_lr,

            "train_loss": train_metrics["loss"],

            "train_accuracy":
                train_metrics["accuracy"],

            "train_macro_f1":
                train_metrics["macro_f1"],

            "train_weighted_f1":
                train_metrics["weighted_f1"],

            "val_loss": val_metrics["loss"],

            "val_accuracy":
                val_metrics["accuracy"],

            "val_macro_f1":
                val_metrics["macro_f1"],

            "val_weighted_f1":
                val_metrics["weighted_f1"],

            "epoch_time": epoch_time
        }

        history.append(epoch_history)

        # Print epoch results
        print(f"\nEpoch [{epoch}/{EPOCHS}]")

        print("-" * 50)

        print(
            f"Train Loss       : "
            f"{train_metrics['loss']:.4f}"
        )

        print(
            f"Train Accuracy   : "
            f"{train_metrics['accuracy']:.4f}"
        )

        print(
            f"Train Macro F1   : "
            f"{train_metrics['macro_f1']:.4f}"
        )

        print(
            f"Train Weighted F1: "
            f"{train_metrics['weighted_f1']:.4f}"
        )

        print(
            f"Val Loss         : "
            f"{val_metrics['loss']:.4f}"
        )

        print(
            f"Val Accuracy     : "
            f"{val_metrics['accuracy']:.4f}"
        )

        print(
            f"Val Macro F1     : "
            f"{val_metrics['macro_f1']:.4f}"
        )

        print(
            f"Val Weighted F1  : "
            f"{val_metrics['weighted_f1']:.4f}"
        )

        print(
            f"Learning Rate    : "
            f"{current_lr:.6f}"
        )

        print(
            f"Epoch Time       : "
            f"{epoch_time:.2f} seconds"
        )

        # Save best model
        if val_metrics["weighted_f1"] > best_f1:

            best_f1 = val_metrics["weighted_f1"]

            best_epoch = epoch

            patience_counter = 0

            save_checkpoint(
                epoch,
                val_metrics
            )

            print("Best model saved successfully!")

        else:

            patience_counter += 1

            print(
                f"No improvement: "
                f"{patience_counter}/{PATIENCE}"
            )

        # Save training history after every epoch
        with open(
            HISTORY_PATH,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                history,
                f,
                indent=4
            )

        # Early stopping
        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered!")

            break

    total_time = time.time() - start_time

    print("\n========== TRAINING COMPLETED ==========")

    print("Best epoch:", best_epoch)

    print(
        f"Best validation weighted F1: "
        f"{best_f1:.4f}"
    )

    print(
        f"Total training time: "
        f"{total_time / 60:.2f} minutes"
    )

    print("Best model saved at:", MODEL_PATH)

    print("Training history saved at:", HISTORY_PATH)


# ==================================================
# 15. EXECUTE TRAINING
# ==================================================

if __name__ == "__main__":

    train()
