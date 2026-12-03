<div align="center">

# 🧠 EmotionSense AI

### Speaker-Aware Conversational Emotion Recognition

*Understanding emotions beyond individual sentences through conversational context and speaker identity.*

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![MELD](https://img.shields.io/badge/Dataset-MELD-6366F1?style=for-the-badge)

![Accuracy](https://img.shields.io/badge/Test%20Accuracy-52.84%25-blue?style=flat-square)
![Weighted F1](https://img.shields.io/badge/Weighted%20F1-56.55%25-brightgreen?style=flat-square)
![Macro F1](https://img.shields.io/badge/Macro%20F1-41.05%25-orange?style=flat-square)
![Parameters](https://img.shields.io/badge/Trainable%20Parameters-366407-purple?style=flat-square)

[Overview](#overview) • [Architecture](#model-architecture) • [Results](#experimental-results) • [Installation](#getting-started) • [Deployment](#streamlit-deployment)

<!-- Add your verified public Streamlit URL here after deployment. -->

</div>

---

## Overview

EmotionSense AI is a text-only **Emotion Recognition in Conversations (ERC)** research prototype built using frozen BERT embeddings, trainable speaker embeddings and a unidirectional Gated Recurrent Unit (GRU). Unlike independent utterance classifiers, it incorporates preceding conversational context when predicting an emotion for each utterance.

The system covers the complete machine learning lifecycle: dataset preprocessing, semantic feature extraction, dialogue batching, model training, held-out evaluation, streaming inference and an interactive Streamlit interface.

### Key features

- Context-aware, seven-class emotion classification using MELD.
- Attention-mask mean pooling of pretrained BERT token representations.
- Trainable speaker identity embeddings and sequential dialogue modelling.
- Dynamic padding, packed sequences and masked loss computation.
- Class-weighted training, gradient clipping, learning-rate scheduling and early stopping.
- Streaming inference with cached GRU hidden states.
- Streamlit chat interface with emotion scores, timelines, speaker analytics and JSON/CSV exports.
- CPU-compatible training of the lightweight recurrent classifier using precomputed BERT features.

## Emotion classes

| 😠 Anger | 🤢 Disgust | 😨 Fear | 😊 Joy | 😐 Neutral | 😢 Sadness | 😲 Surprise |
|---|---|---|---|---|---|---|
| 0 | 1 | 2 | 3 | 4 | 5 | 6 |

## Model architecture

```mermaid
flowchart TD
    A[Utterance text] --> B[Frozen BERT Base Uncased]
    B --> C[Masked mean pooling: 768]
    S[Speaker identity] --> E[Trainable embedding: 32]
    C --> F[Concatenation: 800]
    E --> F
    F --> G[Unidirectional GRU: 128]
    H[Previous hidden state] --> G
    G --> I[Dropout: 0.3]
    G --> J[Updated hidden state]
    I --> K[Linear classifier: 7 logits]
    K --> L[Emotion prediction]
```

For utterance $t$, the model computes:

$$x_t = [\mathrm{BERT}(u_t); E(s_t)]$$

$$h_t = \mathrm{GRU}(x_t,h_{t-1})$$

$$z_t = W h_t + b$$

The classifier returns raw logits during training. Softmax is applied during inference to obtain normalized emotion scores.

| Component | Configuration | Parameters |
|---|---|---:|
| BERT encoder | bert-base-uncased, frozen | Excluded from trainable count |
| Speaker embedding | 262 × 32 | 8,384 |
| GRU | Input 800, hidden 128, one layer | 357,120 |
| Dropout | 0.3 | 0 |
| Linear classifier | 128 → 7 | 903 |
| **Total trainable** | | **366,407** |

The speaker vocabulary contains 260 training identities plus padding and unknown-speaker IDs. This is a speaker-aware sequential architecture, not an implementation of DialogueRNN or DialogueGCN.

## Dataset

The project uses the textual modality of [MELD — Multimodal EmotionLines Dataset](https://github.com/declare-lab/MELD), a conversational emotion dataset derived from the television series *Friends*. Audio and visual modalities are not used.

| Split | Dialogues | Utterances | Maximum dialogue length |
|---|---:|---:|---:|
| Train | 1,038 | 9,989 | 24 |
| Validation | 114 | 1,109 | 23 |
| Test | 280 | 2,610 | 33 |
| **Total** | **1,432** | **13,708** | **33** |

Speaker and emotion mappings are derived from training data. Dialogues are grouped by dialogue ID and ordered by utterance ID. Validation data is used for checkpoint selection; the test split is reserved for final evaluation.

## Training pipeline

```mermaid
flowchart LR
    A[MELD CSV] --> B[Preprocessing]
    B --> C[BERT features]
    C --> D[Dialogue sequences]
    D --> E[Padding and masking]
    E --> F[Speaker-aware GRU]
    F --> G[Weighted loss]
    G --> H[AdamW updates]
    H --> I[Validation F1]
    I --> J[Best checkpoint]
```

| Hyperparameter | Value |
|---|---|
| BERT maximum token length | 128 |
| Batch size | 16 dialogues |
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Weight decay | 0.0001 |
| Maximum epochs | 30 |
| Loss | Weighted CrossEntropyLoss |
| Class weights | Inverse training-class frequency, N / (C × N_c) |
| Gradient clipping | 1.0 |
| Scheduler | ReduceLROnPlateau, factor 0.5, patience 2 |
| Early stopping patience | 5 epochs |
| Selection metric | Validation weighted F1 |
| Random seed | 42 |
| Best checkpoint | Epoch 5 |
| Evaluation device | CPU |

## Experimental results

### Held-out test performance

| Metric | Majority baseline | Speaker-Aware GRU | Improvement (percentage points) |
|---|---:|---:|---:|
| Accuracy | 48.12% | **52.84%** | +4.72 |
| Macro F1 | 9.28% | **41.05%** | +31.77 |
| Weighted F1 | 31.27% | **56.55%** | +25.28 |

The majority baseline predicts the most frequent training emotion (neutral) for every test utterance. The trained model correctly classified **1,379 of 2,610** test utterances. Its weighted test loss was **1.4528**.

### Validation vs test

| Metric | Validation (epoch 5) | Test |
|---|---:|---:|
| Accuracy | 53.02% | 52.84% |
| Macro F1 | 42.12% | 41.05% |
| Weighted F1 | 55.56% | 56.55% |
| Weighted loss | 1.4727 | 1.4528 |

### Per-class classification report

| Emotion | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Anger | 0.5769 | 0.3478 | 0.4340 | 345 |
| Disgust | 0.0993 | 0.4412 | 0.1622 | 68 |
| Fear | 0.0880 | 0.3800 | 0.1429 | 50 |
| Joy | 0.6049 | 0.5522 | 0.5774 | 402 |
| Neutral | 0.8235 | 0.5796 | 0.6804 | 1,256 |
| Sadness | 0.3397 | 0.3413 | 0.3405 | 208 |
| Surprise | 0.4458 | 0.6726 | 0.5362 | 281 |
| **Macro average** | **0.4254** | **0.4735** | **0.4105** | **2,610** |
| **Weighted average** | **0.6451** | **0.5284** | **0.5655** | **2,610** |

Neutral, joy and surprise achieve the strongest F1 scores. Fear and disgust exhibit low precision despite higher recall, suggesting substantial minority-class false positives. Inverse-frequency weighting is a possible contributor that requires controlled experiments to verify.

### Evaluation visualizations

<div align="center">
<table>
<tr><td align="center"><b>Confusion matrix</b><br><img src="results/confusion_matrix.png" width="440" alt="Test confusion matrix"></td><td align="center"><b>Normalized confusion matrix</b><br><img src="results/normalized_confusion_matrix.png" width="440" alt="Row-normalized confusion matrix"></td></tr>
<tr><td align="center"><b>Loss curves</b><br><img src="results/loss_curve.png" width="440" alt="Training and validation loss"></td><td align="center"><b>Weighted F1 curves</b><br><img src="results/weighted_f1_curve.png" width="440" alt="Training and validation weighted F1"></td></tr>
<tr><td align="center"><b>Accuracy curves</b><br><img src="results/accuracy_curve.png" width="440" alt="Accuracy learning curves"></td><td align="center"><b>Macro F1 curves</b><br><img src="results/macro_f1_curve.png" width="440" alt="Macro F1 learning curves"></td></tr>
</table>
<img src="results/class_performance.png" width="780" alt="Per-class precision recall and F1">
</div>

See [evaluation metrics](results/evaluation_metrics.json) and [classification report](results/classification_report.csv) for machine-readable results.

## Real-time inference

The unidirectional GRU retains its hidden state across utterances. Each new message requires only one recurrent step instead of replaying the complete dialogue. BERT encodes the new utterance, while the previous GRU state supplies conversational context.

```mermaid
sequenceDiagram
    participant U as User
    participant B as BERT
    participant G as Speaker-aware GRU
    U->>B: Speaker + utterance 1
    B->>G: Text features (speaker ID embedded separately)
    G-->>U: Emotion scores + prediction
    Note over G: Cache hidden state
    U->>B: Speaker + utterance 2
    B->>G: New text features
    Note over G: Reuse previous hidden state
    G-->>U: Context-aware prediction
```

```python
# Run from src/ or add src/ to your Python import path.
from predict import RealTimeEmotionRecognizer

recognizer = RealTimeEmotionRecognizer()

result = recognizer.predict("Ross", "I finally got the job!")
print(result["predicted_emotion"], result["confidence"])

result = recognizer.predict("Rachel", "Really? That's amazing!")
print(result["predicted_emotion"])

recognizer.reset_conversation()
```

Predictions depend on the trained checkpoint; the example does not prescribe expected labels or scores.

## Streamlit application

The interface is designed around four tabs:

| Tab | Functionality |
|---|---|
| Live Conversation | Speaker selection, chat history, emotion scores and inference latency |
| Conversation Analytics | Emotion distribution, timeline and speaker-wise breakdown |
| Model Evaluation | Baseline comparison, learning curves and classification report |
| About | Architecture, dataset and limitations |

The implementation caches model resources and maintains separate conversation states for individual sessions. Users can reset context and export their conversation as JSON or CSV.

<!-- Optional: add an actual screenshot at assets/dashboard.png, then uncomment:
![Streamlit dashboard](assets/dashboard.png)
-->

## Repository structure

```text
.
├── src/
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── data_pipeline.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── app.py
├── checkpoints/
│   ├── best_model.pth
│   └── training_history.json
├── results/
│   ├── evaluation_metrics.json
│   ├── classification_report.csv
│   ├── confusion_matrix.png
│   └── ...
├── .streamlit/
│   └── config.toml
├── requirements.txt
├── .gitignore
└── README.md
```

Raw datasets, preprocessed CSVs and extracted features are generated or obtained locally and are not required for inference.

## Getting started

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/Speaker-Aware-Emotion-Recognition.git
cd Speaker-Aware-Emotion-Recognition
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Python 3.10 is a reasonable starting environment; use dependency versions compatible with the original training environment. For reproducibility, pin the versions after testing.

### 2. Run inference with a trained checkpoint

Place `best_model.pth` from training in `checkpoints/`. Use only trusted checkpoints. The BERT tokenizer and encoder are downloaded from Hugging Face on first use if not already cached.

```bash
python src/predict.py
```

Interactive commands: `/history`, `/reset`, `/save`, `/exit`.

### 3. Launch the web application

```bash
streamlit run src/app.py
```

Open http://localhost:8501 in your browser.

### 4. Reproduce training and evaluation (optional)

Download MELD from its official repository and place the raw CSV files where your preprocessing script expects them. Follow the dataset's usage terms.

```bash
python src/preprocessing.py
python src/feature_extraction.py
python src/data_pipeline.py
python src/model.py
python src/train.py
python src/evaluate.py
```

The feature extraction stage should generate `features/text/{train,dev,test}_text_features.npy` and the corresponding `_metadata.csv` files. Training saves the best checkpoint and epoch history under `checkpoints/`. Evaluation saves reports and plots under `results/`.

## Streamlit deployment

1. Push the source code, `requirements.txt`, Streamlit configuration and permitted checkpoint to GitHub. Include aggregate evaluation reports and plots.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Create an app from the repository, select the `main` branch and set the entry point to `src/app.py`.
4. Choose a compatible Python version and deploy. Inspect startup logs and verify predictions, reset behaviour and session isolation.

BERT is the main memory and startup cost. Cloud hosting resource limits may require a CPU-specific PyTorch installation or a smaller encoder (which would require compatible feature extraction and retraining). Do not publish raw conversations or private prediction exports.

## Limitations and research roadmap

- The model is text-only and cannot directly observe vocal tone, facial expression or body language.
- Unseen speakers share an unknown-speaker embedding that may be poorly trained.
- Softmax scores are not calibrated probabilities of correctness.
- Fear and disgust recognition remain weak; the system is not suitable for clinical diagnosis or high-stakes decisions.
- Performance on conversations outside MELD, including longer dialogues and unfamiliar speakers, is unverified.
- Improvement over the majority baseline does not establish the benefit of speaker embeddings or recurrent context.

| Planned experiment | Research question |
|---|---|
| BERT + Linear | How effective are context-free text features? |
| BERT + GRU | Does sequential context improve classification? |
| BERT + Speaker Embedding + GRU | Does speaker identity add value over the GRU baseline? |
| Alternative class weighting | Can minority-class precision improve? |
| Multiple random seeds | How stable are the measured results? |
| Calibration and latency benchmarking | How reliable and efficient is inference? |

Use validation data for model development and report final held-out results without selecting configurations on the test set.

## Technology stack

**Deep learning:** PyTorch · Hugging Face Transformers · BERT · GRU  
**Data and evaluation:** NumPy · Pandas · scikit-learn · Matplotlib · Seaborn  
**Application:** Streamlit · Plotly  
**Development:** Python · Git · GitHub

## References and acknowledgements

- Poria et al. (2019). [MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations](https://aclanthology.org/P19-1050/).
- Devlin et al. (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/).
- Cho et al. (2014). [Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation](https://aclanthology.org/D14-1179/).

This project uses third-party datasets and pretrained models subject to their respective terms. No project license is asserted here; add a license after reviewing those terms and choosing one for your own code.

## Author

**Tulasi Prasad Kumbhar** — AI/ML Developer  
[LinkedIn](https://www.linkedin.com/in/tulasi-prasad-kumbhar)

---
<div align="center">

**EmotionSense AI** · Conversational AI · Natural Language Processing · Deep Learning

If you find this project useful, consider starring the repository. ⭐

</div>
