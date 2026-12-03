import os
import pandas as pd
import torch
import numpy as np
from transformers import BertTokenizer, BertModel
from tqdm import tqdm

# 1. Directory setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "preprocessed")
FEATURE_DIR = os.path.join(BASE_DIR, "features", "text")

os.makedirs(FEATURE_DIR, exist_ok=True)

# 2. Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# 3. Load pretrained BERT
tokenizer = BertTokenizer.from_pretrained(
    "bert-base-uncased"
)

model = BertModel.from_pretrained(
    "bert-base-uncased"
).to(device)

model.eval()

# 4. Feature extraction function
def extract_text_features(texts, batch_size=16):

    features = []

    for i in tqdm(range(0, len(texts), batch_size)):

        batch = texts[i:i + batch_size]

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        # Token embeddings
        embeddings = outputs.last_hidden_state

        # Attention mask
        mask = inputs["attention_mask"].unsqueeze(-1)

        # Mean pooling
        pooled = (embeddings * mask).sum(dim=1)
        pooled = pooled / mask.sum(dim=1).clamp(min=1)

        features.append(pooled.cpu().numpy())

    return np.concatenate(features, axis=0)


# 5. Process each dataset separately
for split in ["train", "dev", "test"]:

    print(f"\nExtracting {split} features...")

    # Load preprocessed dataset
    df = pd.read_csv(
        os.path.join(DATA_DIR, f"{split}_clean.csv")
    )

    # Extract utterances
    texts = df["cleaned_utterance"].fillna("").tolist()

    # Generate BERT embeddings
    text_features = extract_text_features(texts)

    print("Feature shape:", text_features.shape)

    # Save embeddings
    np.save(
        os.path.join(
            FEATURE_DIR,
            f"{split}_text_features.npy"
        ),
        text_features
    )

    # Save corresponding metadata
    df[
        ["Split", "Dialogue_ID", "Utterance_ID",
         "Speaker", "Emotion"]
    ].to_csv(
        os.path.join(
            FEATURE_DIR,
            f"{split}_metadata.csv"
        ),
        index=False
    )

print("\nAll text features extracted successfully")