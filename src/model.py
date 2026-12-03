
import torch
import torch.nn as nn

from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence
)


# ==================================================
# 1. SPEAKER-AWARE GRU MODEL
# ==================================================

class SpeakerAwareGRU(nn.Module):

    def __init__(
        self,
        num_speakers,
        num_classes=7,
        text_dim=768,
        speaker_dim=32,
        hidden_dim=128,
        num_layers=1,
        dropout=0.3
    ):

        super(SpeakerAwareGRU, self).__init__()

        self.text_dim = text_dim
        self.speaker_dim = speaker_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        # ==========================================
        # 2. SPEAKER EMBEDDING LAYER
        # ==========================================

        self.speaker_embedding = nn.Embedding(
            num_embeddings=num_speakers,
            embedding_dim=speaker_dim,
            padding_idx=0
        )

        # ==========================================
        # 3. FEATURE FUSION DIMENSION
        # ==========================================

        self.input_dim = text_dim + speaker_dim

        # ==========================================
        # 4. GRU CONTEXT MODELLING
        # ==========================================

        self.gru = nn.GRU(
            input_size=self.input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # ==========================================
        # 5. DROPOUT LAYER
        # ==========================================

        self.dropout = nn.Dropout(dropout)

        # ==========================================
        # 6. EMOTION CLASSIFICATION LAYER
        # ==========================================

        self.classifier = nn.Linear(
            hidden_dim,
            num_classes
        )

    # ==============================================
    # 7. FORWARD PROPAGATION
    # ==============================================

    def forward(
        self,
        text_features,
        speaker_ids,
        lengths
    ):

        # Input shapes:
        # text_features: (B, L, 768)
        # speaker_ids:   (B, L)
        # lengths:       (B,)

        # Generate speaker embeddings
        speaker_features = self.speaker_embedding(
            speaker_ids
        )

        # Shape: (B, L, 32)

        # Concatenate text and speaker features
        fused_features = torch.cat(
            [text_features, speaker_features],
            dim=-1
        )

        # Shape: (B, L, 800)

        # Pack sequences to ignore padded utterances
        packed_features = pack_padded_sequence(
            fused_features,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        # Pass through GRU
        packed_output, hidden_state = self.gru(
            packed_features
        )

        # Convert packed output back to padded tensor
        gru_output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=text_features.size(1)
        )

        # Shape: (B, L, 128)

        # Apply dropout
        gru_output = self.dropout(gru_output)

        # Generate emotion classification logits
        logits = self.classifier(gru_output)

        # Shape: (B, L, 7)

        return logits


# ==================================================
# 8. COUNT MODEL PARAMETERS
# ==================================================

def count_parameters(model):

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\n========== MODEL PARAMETERS ==========")

    print(f"Total parameters: {total_params:,}")

    print(f"Trainable parameters: {trainable_params:,}")

    print(
        f"Non-trainable parameters: "
        f"{total_params - trainable_params:,}"
    )


# ==================================================
# 9. MODEL VERIFICATION
# ==================================================

if __name__ == "__main__":

    from data_pipeline import (
        train_loader,
        num_speakers,
        num_classes
    )

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("\nUsing device:", device)

    # Initialize model
    model = SpeakerAwareGRU(
        num_speakers=num_speakers,
        num_classes=num_classes,
        text_dim=768,
        speaker_dim=32,
        hidden_dim=128,
        num_layers=1,
        dropout=0.3
    ).to(device)

    print("\n========== MODEL ARCHITECTURE ==========")

    print(model)

    # Count parameters
    count_parameters(model)

    # Get one training batch
    batch = next(iter(train_loader))

    text_features = batch["text_features"].to(device)

    speaker_ids = batch["speaker_ids"].to(device)

    emotion_ids = batch["emotion_ids"].to(device)

    lengths = batch["lengths"]

    mask = batch["mask"].to(device)

    # Evaluation mode for forward verification
    model.eval()

    with torch.no_grad():

        logits = model(
            text_features,
            speaker_ids,
            lengths
        )

        predictions = torch.argmax(
            logits,
            dim=-1
        )

        # Calculate sample loss
        criterion = nn.CrossEntropyLoss(
            ignore_index=-100
        )

        loss = criterion(
            logits.reshape(-1, num_classes),
            emotion_ids.reshape(-1)
        )

    # Print tensor shapes
    print("\n========== FORWARD PASS ==========")

    print("Text features:", text_features.shape)

    print("Speaker IDs:", speaker_ids.shape)

    print("Conversation lengths:", lengths)

    print("Output logits:", logits.shape)

    print("Predictions:", predictions.shape)

    print("Emotion labels:", emotion_ids.shape)

    print("Mask:", mask.shape)

    print("Sample loss:", loss.item())

    # ==============================================
    # 10. VERIFY MODEL OUTPUT
    # ==============================================

    assert logits.shape == (
        text_features.size(0),
        text_features.size(1),
        num_classes
    )

    assert predictions.shape == emotion_ids.shape

    assert torch.isfinite(logits).all()

    assert torch.isfinite(loss).item()

    # Extract only valid utterance predictions
    valid_predictions = predictions[mask]

    valid_labels = emotion_ids[mask]

    assert len(valid_predictions) == len(valid_labels)

    print("\nValid predictions:", valid_predictions.shape)

    print("Valid labels:", valid_labels.shape)

    print("\nFirst 10 predictions:")

    print(valid_predictions[:10].cpu())

    print("\nFirst 10 actual labels:")

    print(valid_labels[:10].cpu())

    print("\nModel verification successful!")

    print("Ready for model training.")
