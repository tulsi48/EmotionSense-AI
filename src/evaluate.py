
import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from data_pipeline import (
    test_loader,
    test_metadata,
    emotion2id,
    speaker2id,
    num_classes
)

from model import SpeakerAwareGRU


# ==================================================
# 1. DIRECTORY SETUP
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

CHECKPOINT_DIR = os.path.join(
    BASE_DIR, "checkpoints"
)

RESULTS_DIR = os.path.join(
    BASE_DIR, "results"
)

os.makedirs(RESULTS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    CHECKPOINT_DIR, "best_model.pth"
)

HISTORY_PATH = os.path.join(
    CHECKPOINT_DIR, "training_history.json"
)


# ==================================================
# 2. DEVICE SELECTION
# ==================================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("\nUsing device:", device)


# ==================================================
# 3. LOAD TRAINED MODEL
# ==================================================

def load_model():

    if not os.path.exists(MODEL_PATH):

        raise FileNotFoundError(
            "best_model.pth not found. "
            "Run train.py first."
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    # Verify mappings match training
    if checkpoint["emotion2id"] != emotion2id:

        raise ValueError(
            "Emotion mapping mismatch!"
        )

    if checkpoint["speaker2id"] != speaker2id:

        raise ValueError(
            "Speaker mapping mismatch!"
        )

    # Load saved model configuration
    model_config = checkpoint["model_config"]

    # Initialize architecture
    model = SpeakerAwareGRU(
        **model_config
    ).to(device)

    # Load trained weights
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # Set evaluation mode
    model.eval()

    print("\n========== MODEL LOADED ==========")

    print("Checkpoint epoch:", checkpoint["epoch"])

    print(
        "Validation metrics:",
        checkpoint["validation_metrics"]
    )

    print(model)

    return model, checkpoint


# ==================================================
# 4. EMOTION LABELS
# ==================================================

id2emotion = {
    idx: emotion
    for emotion, idx in emotion2id.items()
}

class_ids = list(range(num_classes))

class_names = [
    id2emotion[idx]
    for idx in class_ids
]


# ==================================================
# 5. TEST EVALUATION FUNCTION
# ==================================================

def evaluate(model, loader, class_weights):

    model.eval()

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        ignore_index=-100
    )

    total_loss = 0.0
    total_weight = 0.0

    all_predictions = []
    all_labels = []
    all_probabilities = []

    with torch.no_grad():

        for batch in tqdm(
            loader,
            desc="Evaluating test dataset"
        ):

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

            # Forward propagation
            logits = model(
                text_features,
                speaker_ids,
                lengths
            )

            # Remove padded utterances
            valid_logits = logits[mask]

            valid_labels = emotion_ids[mask]

            # Calculate weighted loss
            loss = criterion(
                valid_logits,
                valid_labels
            )

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Non-finite test loss detected"
                )

            batch_weight = class_weights[
                valid_labels
            ].sum().item()

            total_loss += (
                loss.item() * batch_weight
            )

            total_weight += batch_weight

            # Convert logits into probabilities
            probabilities = torch.softmax(
                valid_logits,
                dim=-1
            )

            # Predicted emotion IDs
            predictions = torch.argmax(
                valid_logits,
                dim=-1
            )

            # Store predictions
            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                valid_labels.cpu().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().tolist()
            )

    # Convert to NumPy arrays
    all_predictions = np.array(
        all_predictions
    )

    all_labels = np.array(
        all_labels
    )

    all_probabilities = np.array(
        all_probabilities
    )

    # Verify no utterances were lost
    assert len(all_predictions) == len(all_labels)

    assert len(all_labels) == len(test_metadata)

    assert all_probabilities.shape == (
        len(all_labels),
        num_classes
    )

    test_loss = total_loss / total_weight

    return (
        all_labels,
        all_predictions,
        all_probabilities,
        test_loss
    )


# ==================================================
# 6. CALCULATE EVALUATION METRICS
# ==================================================

def calculate_metrics(labels, predictions, test_loss):

    metrics = {

        "test_loss": float(test_loss),

        "accuracy": float(
            accuracy_score(
                labels,
                predictions
            )
        ),

        "macro_precision": float(
            precision_score(
                labels,
                predictions,
                labels=class_ids,
                average="macro",
                zero_division=0
            )
        ),

        "macro_recall": float(
            recall_score(
                labels,
                predictions,
                labels=class_ids,
                average="macro",
                zero_division=0
            )
        ),

        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                labels=class_ids,
                average="macro",
                zero_division=0
            )
        ),

        "weighted_precision": float(
            precision_score(
                labels,
                predictions,
                labels=class_ids,
                average="weighted",
                zero_division=0
            )
        ),

        "weighted_recall": float(
            recall_score(
                labels,
                predictions,
                labels=class_ids,
                average="weighted",
                zero_division=0
            )
        ),

        "weighted_f1": float(
            f1_score(
                labels,
                predictions,
                labels=class_ids,
                average="weighted",
                zero_division=0
            )
        ),

        "micro_f1": float(
            f1_score(
                labels,
                predictions,
                labels=class_ids,
                average="micro",
                zero_division=0
            )
        )
    }

    print("\n========== TEST RESULTS ==========")

    for name, value in metrics.items():

        print(f"{name:22s}: {value:.4f}")

    return metrics


# ==================================================
# 7. CLASSIFICATION REPORT
# ==================================================

def generate_classification_report(
    labels,
    predictions
):

    print("\n========== CLASSIFICATION REPORT ==========")

    report = classification_report(
        labels,
        predictions,
        labels=class_ids,
        target_names=class_names,
        digits=4,
        zero_division=0
    )

    print(report)

    # Convert report to dictionary
    report_dict = classification_report(
        labels,
        predictions,
        labels=class_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    # Save text report
    with open(
        os.path.join(
            RESULTS_DIR,
            "classification_report.txt"
        ),
        "w",
        encoding="utf-8"
    ) as f:

        f.write(report)

    # Save CSV report
    report_df = pd.DataFrame(
        report_dict
    ).transpose()

    report_df.to_csv(
        os.path.join(
            RESULTS_DIR,
            "classification_report.csv"
        )
    )

    return report_dict


# ==================================================
# 8. CONFUSION MATRIX
# ==================================================

def plot_confusion_matrix(labels, predictions):

    cm = confusion_matrix(
        labels,
        predictions,
        labels=class_ids
    )

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title(
        "Speaker-Aware GRU - Confusion Matrix"
    )

    plt.xlabel("Predicted Emotion")

    plt.ylabel("Actual Emotion")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "confusion_matrix.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Save numerical confusion matrix
    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    ).to_csv(
        os.path.join(
            RESULTS_DIR,
            "confusion_matrix.csv"
        )
    )

    print("Confusion matrix saved successfully!")


# ==================================================
# 9. NORMALIZED CONFUSION MATRIX
# ==================================================

def plot_normalized_confusion_matrix(
    labels,
    predictions
):

    cm = confusion_matrix(
        labels,
        predictions,
        labels=class_ids,
        normalize="true"
    )

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        cm,
        annot=True,
        fmt=".2%",
        cmap="Blues",
        vmin=0,
        vmax=1,
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title(
        "Normalized Confusion Matrix"
    )

    plt.xlabel("Predicted Emotion")

    plt.ylabel("Actual Emotion")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "normalized_confusion_matrix.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Normalized confusion matrix saved!")


# ==================================================
# 10. PER-CLASS PERFORMANCE GRAPH
# ==================================================

def plot_class_performance(report_dict):

    precision = [
        report_dict[name]["precision"]
        for name in class_names
    ]

    recall = [
        report_dict[name]["recall"]
        for name in class_names
    ]

    f1 = [
        report_dict[name]["f1-score"]
        for name in class_names
    ]

    x = np.arange(len(class_names))

    width = 0.25

    plt.figure(figsize=(12, 6))

    plt.bar(
        x - width,
        precision,
        width,
        label="Precision"
    )

    plt.bar(
        x,
        recall,
        width,
        label="Recall"
    )

    plt.bar(
        x + width,
        f1,
        width,
        label="F1 Score"
    )

    plt.xticks(
        x,
        class_names,
        rotation=30
    )

    plt.ylim(0, 1)

    plt.ylabel("Score")

    plt.title(
        "Emotion-wise Classification Performance"
    )

    plt.legend()

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "class_performance.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Class performance graph saved!")


# ==================================================
# 11. TRAINING AND VALIDATION CURVES
# ==================================================

def plot_training_history(best_epoch):

    if not os.path.exists(HISTORY_PATH):

        print(
            "Training history not found. "
            "Skipping learning curves."
        )

        return

    with open(
        HISTORY_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        history = json.load(f)

    history = pd.DataFrame(history)

    epochs = history["epoch"]

    # Save training history as CSV
    history.to_csv(
        os.path.join(
            RESULTS_DIR,
            "training_history.csv"
        ),
        index=False
    )

    graph_configs = [

        (
            "train_loss",
            "val_loss",
            "Training vs Validation Loss",
            "Loss",
            "loss_curve.png"
        ),

        (
            "train_accuracy",
            "val_accuracy",
            "Training vs Validation Accuracy",
            "Accuracy",
            "accuracy_curve.png"
        ),

        (
            "train_weighted_f1",
            "val_weighted_f1",
            "Training vs Validation Weighted F1",
            "Weighted F1",
            "weighted_f1_curve.png"
        ),

        (
            "train_macro_f1",
            "val_macro_f1",
            "Training vs Validation Macro F1",
            "Macro F1",
            "macro_f1_curve.png"
        )
    ]

    for (
        train_column,
        val_column,
        title,
        ylabel,
        filename
    ) in graph_configs:

        plt.figure(figsize=(10, 6))

        plt.plot(
            epochs,
            history[train_column],
            marker="o",
            label="Training"
        )

        plt.plot(
            epochs,
            history[val_column],
            marker="s",
            label="Validation"
        )

        plt.axvline(
            best_epoch,
            linestyle="--",
            label=f"Best epoch: {best_epoch}"
        )

        plt.title(title)

        plt.xlabel("Epoch")

        plt.ylabel(ylabel)

        plt.legend()

        plt.grid(alpha=0.3)

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                RESULTS_DIR,
                filename
            ),
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    print("Training curves saved successfully!")


# ==================================================
# 12. SAVE INDIVIDUAL PREDICTIONS
# ==================================================

def save_predictions(
    labels,
    predictions,
    probabilities
):

    # Match the conversation ordering used
    # in create_conversations()
    metadata = test_metadata.sort_values(
        ["Dialogue_ID", "Utterance_ID"]
    ).reset_index(drop=True)

    # Verify prediction and metadata alignment
    assert len(metadata) == len(predictions)

    assert np.array_equal(
        metadata["Emotion_ID"].to_numpy(),
        labels
    ), "Prediction and metadata alignment mismatch!"

    results = metadata[
        [
            "Dialogue_ID",
            "Utterance_ID",
            "Speaker",
            "Speaker_ID"
        ]
    ].copy()

    results["Actual_Emotion_ID"] = labels

    results["Predicted_Emotion_ID"] = predictions

    results["Actual_Emotion"] = [
        id2emotion[int(label)]
        for label in labels
    ]

    results["Predicted_Emotion"] = [
        id2emotion[int(pred)]
        for pred in predictions
    ]

    results["Confidence"] = np.max(
        probabilities,
        axis=1
    )

    results["Correct"] = (
        labels == predictions
    )

    # Save probability for every emotion
    for idx, name in enumerate(class_names):

        results[f"Probability_{name}"] = (
            probabilities[:, idx]
        )

    # Save all predictions
    results.to_csv(
        os.path.join(
            RESULTS_DIR,
            "test_predictions.csv"
        ),
        index=False
    )

    # Save only incorrect predictions
    incorrect = results[
        results["Correct"] == False
    ]

    incorrect.to_csv(
        os.path.join(
            RESULTS_DIR,
            "misclassified_predictions.csv"
        ),
        index=False
    )

    print("\n========== PREDICTION SUMMARY ==========")

    print("Total predictions:", len(results))

    print(
        "Correct predictions:",
        results["Correct"].sum()
    )

    print(
        "Incorrect predictions:",
        len(incorrect)
    )

    print("\nSample predictions:")

    print(
        results[
            [
                "Speaker",
                "Actual_Emotion",
                "Predicted_Emotion",
                "Confidence",
                "Correct"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nPredictions saved successfully!")


# ==================================================
# 13. MAJORITY-CLASS BASELINE
# ==================================================

def evaluate_baseline(labels):

    from data_pipeline import train_metadata

    # Find majority class using training data only
    majority_class = int(
        train_metadata["Emotion_ID"].mode().iloc[0]
    )

    baseline_predictions = np.full(
        len(labels),
        majority_class
    )

    baseline_metrics = {

        "majority_emotion":
            id2emotion[majority_class],

        "accuracy": float(
            accuracy_score(
                labels,
                baseline_predictions
            )
        ),

        "macro_f1": float(
            f1_score(
                labels,
                baseline_predictions,
                labels=class_ids,
                average="macro",
                zero_division=0
            )
        ),

        "weighted_f1": float(
            f1_score(
                labels,
                baseline_predictions,
                labels=class_ids,
                average="weighted",
                zero_division=0
            )
        )
    }

    print("\n========== MAJORITY BASELINE ==========")

    print(
        "Majority emotion:",
        baseline_metrics["majority_emotion"]
    )

    print(
        "Baseline Accuracy:",
        round(baseline_metrics["accuracy"], 4)
    )

    print(
        "Baseline Macro F1:",
        round(baseline_metrics["macro_f1"], 4)
    )

    print(
        "Baseline Weighted F1:",
        round(baseline_metrics["weighted_f1"], 4)
    )

    return baseline_metrics


# ==================================================
# 14. SAVE EVALUATION METRICS
# ==================================================

def save_metrics(
    metrics,
    baseline_metrics,
    checkpoint
):

    results = {

        "model": "SpeakerAwareGRU",

        "best_epoch": checkpoint["epoch"],

        "total_test_utterances":
            len(test_metadata),

        "validation_metrics":
            checkpoint["validation_metrics"],

        "test_metrics": metrics,

        "baseline_metrics": baseline_metrics,

        "weighted_f1_improvement":
            metrics["weighted_f1"]
            - baseline_metrics["weighted_f1"],

        "macro_f1_improvement":
            metrics["macro_f1"]
            - baseline_metrics["macro_f1"]
    }

    with open(
        os.path.join(
            RESULTS_DIR,
            "evaluation_metrics.json"
        ),
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            indent=4
        )

    print("\nEvaluation metrics saved!")


# ==================================================
# 15. MAIN EVALUATION PIPELINE
# ==================================================

def main():

    # Load trained model
    model, checkpoint = load_model()

    # Load class weights used during training
    class_weights = checkpoint[
        "class_weights"
    ].to(device)

    # Evaluate test dataset
    (
        labels,
        predictions,
        probabilities,
        test_loss
    ) = evaluate(
        model,
        test_loader,
        class_weights
    )

    # Calculate metrics
    metrics = calculate_metrics(
        labels,
        predictions,
        test_loss
    )

    # Generate classification report
    report_dict = generate_classification_report(
        labels,
        predictions
    )

    # Confusion matrices
    plot_confusion_matrix(
        labels,
        predictions
    )

    plot_normalized_confusion_matrix(
        labels,
        predictions
    )

    # Per-class performance
    plot_class_performance(
        report_dict
    )

    # Training history graphs
    plot_training_history(
        checkpoint["epoch"]
    )

    # Save individual predictions
    save_predictions(
        labels,
        predictions,
        probabilities
    )

    # Evaluate majority baseline
    baseline_metrics = evaluate_baseline(
        labels
    )

    # Save all evaluation metrics
    save_metrics(
        metrics,
        baseline_metrics,
        checkpoint
    )

    # Final summary
    print("\n========== FINAL SUMMARY ==========")

    print("Model: Speaker-Aware GRU")

    print("Best epoch:", checkpoint["epoch"])

    print("Test utterances:", len(labels))

    print(
        f"Test Accuracy: "
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    print(
        f"Test Macro F1: "
        f"{metrics['macro_f1'] * 100:.2f}%"
    )

    print(
        f"Test Weighted F1: "
        f"{metrics['weighted_f1'] * 100:.2f}%"
    )

    print(
        f"Weighted F1 improvement over baseline: "
        f"{(metrics['weighted_f1'] - baseline_metrics['weighted_f1']) * 100:.2f} percentage points"
    )

    print("\nAll results saved in:", RESULTS_DIR)

    print("\nModel evaluation completed successfully!")


# ==================================================
# 16. EXECUTE EVALUATION
# ==================================================

if __name__ == "__main__":

    main()
