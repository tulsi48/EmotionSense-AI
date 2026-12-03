import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os

sns.set_theme(style='whitegrid')


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset")  

train_df = pd.read_csv(os.path.join(DATA_DIR, "train_sent_emo.csv")).assign(Split="Train")
dev_df = pd.read_csv(os.path.join(DATA_DIR, "dev_sent_emo.csv")).assign(Split="Dev")
test_df = pd.read_csv(os.path.join(DATA_DIR, "test_sent_emo.csv")).assign(Split="Test")

df = pd.concat([train_df, dev_df, test_df], ignore_index=True)
print("Loaded successfully:", df.shape)
print("total utterance =",len(df))
print(df.head())

# Data Cleaning 
# checking null and duplicates:
print(f"missing values:{df.isnull().sum()}")
print(f"duplicates:{df.duplicated().sum()}")
      
# changing utterance text
df["cleaned_utterance"] = (df["Utterance"].astype(str)
                                        .str.replace(r"[\x91\x92]","'", regex = True)
                                        .str.replace(r"[\x93\x94]",'"', regex = True)
                                        .str.strip())


print(df["Emotion"].value_counts())
print(df["Sentiment"].value_counts())
sns.countplot(data=df,x="Emotion")
plt.show()
sns.countplot(data=df,x="Sentiment")
plt.show()
df["Word_Count"] = df["cleaned_utterance"].str.split().str.len()

print(df["Word_Count"].describe())

sns.histplot(df["Word_Count"], bins=30, kde=True)
plt.show()

print("Total speakers:", df["Speaker"].nunique())
print("Total dialogues:", df["Dialogue_ID"].nunique())

print(df.groupby("Dialogue_ID").size().describe())

sns.countplot(
    data=df,
    y="Speaker",
    order=df["Speaker"].value_counts().head(10).index
)
plt.show()





# 2. Organize utterances by dialogue and speaker

# Sort utterances chronologically
df = df.sort_values(
    ["Dialogue_ID", "Utterance_ID"]
).reset_index(drop=True)

# Group by dialogue
dialogues = df.groupby("Dialogue_ID")

print("\nTotal dialogues:", dialogues.ngroups)
print("Total speakers:", df["Speaker"].nunique())

# Group by dialogue and speaker
speaker_dialogues = df.groupby(["Dialogue_ID", "Speaker"])

print("\nUtterances per speaker in each dialogue:")
print(speaker_dialogues.size())

# Store dialogues in a structured dictionary
dialogue_data = {}

for dialogue_id, group in dialogues:
    dialogue_data[dialogue_id] = group[
        ["Utterance_ID", "Speaker", "cleaned_utterance", "Emotion"]
    ].to_dict("records")

# Display first dialogue
print("\nFirst Dialogue:")
print(dialogue_data[0])


# Create directory for preprocessed datasets
PREPROCESSED_DIR = os.path.join(BASE_DIR, "preprocessed")
os.makedirs(PREPROCESSED_DIR, exist_ok=True)

# Save each dataset separately
for split in ["Train", "Dev", "Test"]:

    split_df = df[df["Split"] == split]

    split_df.to_csv(
        os.path.join(
            PREPROCESSED_DIR,
            f"{split.lower()}_clean.csv"
        ),
        index=False
    )

print("Preprocessed datasets saved successfully")