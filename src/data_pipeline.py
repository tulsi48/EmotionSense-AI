import os
import json
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence


# ==================================================
# 1. DIRECTORY SETUP
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

FEATURE_DIR = os.path.join(
    BASE_DIR, "features", "text"
)

BATCH_SIZE = 16
TEXT_DIM = 768
SPEAKER_PAD_ID = 0
SPEAKER_UNK_ID = 1
EMOTION_PAD_ID = -100


# ==================================================
# 2. LOAD SAVED FEATURES AND METADATA
# ==================================================

def load_data(split):

    features = np.load(
        os.path.join(
            FEATURE_DIR,
            f"{split}_text_features.npy"
        )
    )

    metadata = pd.read_csv(
        os.path.join(
            FEATURE_DIR,
            f"{split}_metadata.csv"
        )
    )

    # Verify loaded data
    assert features.ndim == 2
    assert len(features) == len(metadata)
    assert features.shape[1] == TEXT_DIM
    assert np.isfinite(features).all()

    assert not metadata[
        ["Dialogue_ID", "Utterance_ID", "Emotion"]
    ].isnull().any().any()

    assert not metadata.duplicated(
        subset=["Dialogue_ID", "Utterance_ID"]
    ).any()

    return features, metadata


# Load all datasets
train_features, train_metadata = load_data("train")
dev_features, dev_metadata = load_data("dev")
test_features, test_metadata = load_data("test")

print("\n========== LOADED FEATURES ==========")

print("Train features:", train_features.shape)
print("Dev features:", dev_features.shape)
print("Test features:", test_features.shape)


# ==================================================
# 3. SPEAKER ENCODING
# ==================================================

# Create speaker mapping using training data only
unique_speakers = sorted(
    train_metadata["Speaker"].dropna().unique()
)

speaker2id = {
    speaker: idx + 2
    for idx, speaker in enumerate(unique_speakers)
}

# Special tokens
speaker2id["<PAD>"] = SPEAKER_PAD_ID
speaker2id["<UNK>"] = SPEAKER_UNK_ID

num_speakers = len(speaker2id)

print("\n========== SPEAKER ENCODING ==========")

print("Unique speakers:", len(unique_speakers))
print("Total speaker vocabulary:", num_speakers)


# ==================================================
# 4. EMOTION ENCODING
# ==================================================

unique_emotions = sorted(
    train_metadata["Emotion"].unique()
)

emotion2id = {
    emotion: idx
    for idx, emotion in enumerate(unique_emotions)
}

id2emotion = {
    idx: emotion
    for emotion, idx in emotion2id.items()
}

num_classes = len(emotion2id)

print("\n========== EMOTION ENCODING ==========")

print("Emotion mapping:", emotion2id)
print("Number of emotion classes:", num_classes)


# ==================================================
# 5. APPLY ENCODING TO ALL DATASETS
# ==================================================

def encode_metadata(metadata):

    metadata = metadata.copy()

    # Encode speaker names
    metadata["Speaker_ID"] = (
        metadata["Speaker"]
        .map(speaker2id)
        .fillna(SPEAKER_UNK_ID)
        .astype(int)
    )

    # Encode emotion labels
    metadata["Emotion_ID"] = (
        metadata["Emotion"].map(emotion2id)
    )

    # Check for unknown emotion labels
    if metadata["Emotion_ID"].isnull().any():

        raise ValueError(
            "Unknown emotion label detected"
        )

    metadata["Emotion_ID"] = (
        metadata["Emotion_ID"].astype(int)
    )

    return metadata


train_metadata = encode_metadata(train_metadata)
dev_metadata = encode_metadata(dev_metadata)
test_metadata = encode_metadata(test_metadata)

print("\n========== ENCODED METADATA ==========")

print(train_metadata.head())


# ==================================================
# 6. SAVE MAPPINGS
# ==================================================

mappings = {
    "speaker2id": speaker2id,
    "emotion2id": emotion2id,
    "id2emotion": id2emotion,
    "num_speakers": num_speakers,
    "num_classes": num_classes
}

with open(
    os.path.join(FEATURE_DIR, "mappings.json"),
    "w"
) as f:

    json.dump(mappings, f, indent=4)

print("\nMappings saved successfully")


# ==================================================
# 7. SAVE ENCODED METADATA
# ==================================================

for split, metadata in [
    ("train", train_metadata),
    ("dev", dev_metadata),
    ("test", test_metadata)
]:

    metadata.to_csv(
        os.path.join(
            FEATURE_DIR,
            f"{split}_encoded_metadata.csv"
        ),
        index=False
    )

print("Encoded metadata saved successfully")


# ==================================================
# 8. CREATE CONVERSATION SEQUENCES
# ==================================================

def create_conversations(features, metadata):

    conversations = []

    metadata = metadata.reset_index(drop=True)

    # Verify feature and metadata alignment
    assert len(features) == len(metadata)

    # Group utterances by dialogue ID
    grouped = metadata.groupby("Dialogue_ID")

    for dialogue_id, group in grouped:

        # Sort utterances chronologically
        group = group.sort_values("Utterance_ID")

        # Get corresponding feature indices
        indices = group.index.to_numpy()

        # Extract BERT embeddings
        text_features = features[indices]

        # Extract speaker IDs
        speaker_ids = group["Speaker_ID"].to_numpy()

        # Extract emotion labels
        emotion_ids = group["Emotion_ID"].to_numpy()

        # Create one conversation sample
        conversation = {

            "dialogue_id": int(dialogue_id),

            "text_features": torch.tensor(
                text_features,
                dtype=torch.float32
            ),

            "speaker_ids": torch.tensor(
                speaker_ids,
                dtype=torch.long
            ),

            "emotion_ids": torch.tensor(
                emotion_ids,
                dtype=torch.long
            ),

            "length": len(group)
        }

        conversations.append(conversation)

    return conversations


# Create conversation sequences
train_conversations = create_conversations(
    train_features,
    train_metadata
)

dev_conversations = create_conversations(
    dev_features,
    dev_metadata
)

test_conversations = create_conversations(
    test_features,
    test_metadata
)

print("\n========== CONVERSATION SEQUENCES ==========")

print("Training conversations:", len(train_conversations))
print("Validation conversations:", len(dev_conversations))
print("Testing conversations:", len(test_conversations))


# ==================================================
# 9. VERIFY CONVERSATION INTEGRITY
# ==================================================

def verify_conversations(split, conversations, features):

    total_utterances = sum(
        conv["length"] for conv in conversations
    )

    lengths = [
        conv["length"] for conv in conversations
    ]

    assert total_utterances == len(features)

    for conv in conversations:

        length = conv["length"]

        assert conv["text_features"].shape == (
            length, TEXT_DIM
        )

        assert len(conv["speaker_ids"]) == length
        assert len(conv["emotion_ids"]) == length

    print(f"\n{split.upper()} CONVERSATION STATISTICS")

    print("Total conversations:", len(conversations))
    print("Total utterances:", total_utterances)
    print("Minimum length:", min(lengths))
    print("Maximum length:", max(lengths))
    print("Average length:", round(np.mean(lengths), 2))

    print("Conversation verification successful!")


verify_conversations(
    "train",
    train_conversations,
    train_features
)

verify_conversations(
    "dev",
    dev_conversations,
    dev_features
)

verify_conversations(
    "test",
    test_conversations,
    test_features
)


# Inspect first conversation
sample = train_conversations[0]

print("\n========== FIRST CONVERSATION ==========")

print("Dialogue ID:", sample["dialogue_id"])
print("Conversation length:", sample["length"])
print("Text features:", sample["text_features"].shape)
print("Speaker IDs:", sample["speaker_ids"])
print("Emotion IDs:", sample["emotion_ids"])


# ==================================================
# 10. CREATE PYTORCH DATASET
# ==================================================

class ConversationDataset(Dataset):

    def __init__(self, conversations):

        self.conversations = conversations

    def __len__(self):

        return len(self.conversations)

    def __getitem__(self, idx):

        return self.conversations[idx]


# Create datasets
train_dataset = ConversationDataset(
    train_conversations
)

dev_dataset = ConversationDataset(
    dev_conversations
)

test_dataset = ConversationDataset(
    test_conversations
)

print("\n========== PYTORCH DATASET ==========")

print("Train dataset:", len(train_dataset))
print("Dev dataset:", len(dev_dataset))
print("Test dataset:", len(test_dataset))


# ==================================================
# 11. DYNAMIC PADDING AND MASKING
# ==================================================

def collate_fn(batch):

    # Extract text features
    text_features = [
        item["text_features"] for item in batch
    ]

    # Extract speaker IDs
    speaker_ids = [
        item["speaker_ids"] for item in batch
    ]

    # Extract emotion labels
    emotion_ids = [
        item["emotion_ids"] for item in batch
    ]

    # Extract conversation lengths
    lengths = torch.tensor(
        [item["length"] for item in batch],
        dtype=torch.long
    )

    # Pad BERT text features
    text_features = pad_sequence(
        text_features,
        batch_first=True,
        padding_value=0.0
    )

    # Pad speaker IDs
    speaker_ids = pad_sequence(
        speaker_ids,
        batch_first=True,
        padding_value=SPEAKER_PAD_ID
    )

    # Pad emotion labels
    emotion_ids = pad_sequence(
        emotion_ids,
        batch_first=True,
        padding_value=EMOTION_PAD_ID
    )

    # Maximum conversation length in the batch
    max_length = text_features.size(1)

    # Create boolean mask
    mask = (
        torch.arange(max_length).unsqueeze(0)
        < lengths.unsqueeze(1)
    )

    return {

        "text_features": text_features,

        "speaker_ids": speaker_ids,

        "emotion_ids": emotion_ids,

        "lengths": lengths,

        "mask": mask
    }


# ==================================================
# 12. CREATE DATALOADERS
# ==================================================

train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    collate_fn=collate_fn,

    num_workers=0
)


dev_loader = DataLoader(

    dev_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    collate_fn=collate_fn,

    num_workers=0
)


test_loader = DataLoader(

    test_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    collate_fn=collate_fn,

    num_workers=0
)

print("\n========== DATALOADER ==========")

print("Batch size:", BATCH_SIZE)
print("Training batches:", len(train_loader))
print("Validation batches:", len(dev_loader))
print("Testing batches:", len(test_loader))


# ==================================================
# 13. BATCH VERIFICATION FUNCTION
# ==================================================

def verify_batch(batch):

    text_features = batch["text_features"]
    speaker_ids = batch["speaker_ids"]
    emotion_ids = batch["emotion_ids"]
    mask = batch["mask"]
    lengths = batch["lengths"]

    # Verify feature dimensions
    assert text_features.shape[-1] == TEXT_DIM

    # Verify matching tensor dimensions
    assert (
        text_features.shape[:2]
        == speaker_ids.shape
        == emotion_ids.shape
        == mask.shape
    )

    # Verify speaker padding
    assert torch.all(
        speaker_ids[~mask] == SPEAKER_PAD_ID
    )

    # Verify emotion padding
    assert torch.all(
        emotion_ids[~mask] == EMOTION_PAD_ID
    )

    # Verify text feature padding
    assert torch.all(
        text_features[~mask] == 0
    )

    # Verify valid utterance count
    assert (
        mask.sum().item()
        == lengths.sum().item()
    )

    # Verify individual conversation lengths
    assert torch.equal(
        mask.sum(dim=1),
        lengths
    )

    # Verify numerical values
    assert torch.isfinite(text_features).all()

    # Verify speaker ID range
    assert speaker_ids.min().item() >= 0

    assert speaker_ids.max().item() < num_speakers

    # Valid emotion labels
    valid_labels = emotion_ids[mask]

    assert valid_labels.min().item() >= 0

    assert valid_labels.max().item() < num_classes

    # Ensure real utterances do not use PAD speaker ID
    assert torch.all(
        speaker_ids[mask] != SPEAKER_PAD_ID
    )


# ==================================================
# 14. VERIFY COMPLETE DATALOADERS
# ==================================================

if __name__ == "__main__":

    print("\n========== BATCH VERIFICATION ==========")

    batch = next(iter(train_loader))

    print("Text features:", batch["text_features"].shape)
    print("Speaker IDs:", batch["speaker_ids"].shape)
    print("Emotion IDs:", batch["emotion_ids"].shape)
    print("Mask:", batch["mask"].shape)
    print("Lengths:", batch["lengths"])

    print("\nFirst conversation speaker IDs:")
    print(batch["speaker_ids"][0])

    print("\nFirst conversation emotion IDs:")
    print(batch["emotion_ids"][0])

    print("\nFirst conversation mask:")
    print(batch["mask"][0])

    print("\nValid utterances:",
          batch["mask"].sum().item())

    print("Padded utterances:",
          (~batch["mask"]).sum().item())

    # Verify first batch
    verify_batch(batch)

    print("\nFirst batch verification successful!")

    # Verify every batch in every dataset
    for split, loader, features in [
        ("train", train_loader, train_features),
        ("dev", dev_loader, dev_features),
        ("test", test_loader, test_features)
    ]:

        total_valid_utterances = 0

        for batch in loader:

            verify_batch(batch)

            total_valid_utterances += (
                batch["mask"].sum().item()
            )

        assert total_valid_utterances == len(features)

        print(f"\n{split.upper()} DataLoader verified!")

        print(
            "Total valid utterances:",
            total_valid_utterances
        )

    # Final summary
    print("\n========== PIPELINE SUMMARY ==========")

    print("Text feature dimensions:", TEXT_DIM)
    print("Speaker vocabulary size:", num_speakers)
    print("Emotion classes:", num_classes)
    print("Training conversations:", len(train_dataset))
    print("Validation conversations:", len(dev_dataset))
    print("Testing conversations:", len(test_dataset))
    print("Batch size:", BATCH_SIZE)

    print("\nData pipeline completed successfully!")
    print("Ready for GRU model development.")