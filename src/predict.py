
import os
import json
import torch
import torch.nn as nn

from datetime import datetime
from transformers import AutoTokenizer, AutoModel

from model import SpeakerAwareGRU


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

CHECKPOINT_PATH = os.path.join(
    BASE_DIR,
    "checkpoints",
    "best_model.pth"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "results"
)

os.makedirs(RESULTS_DIR, exist_ok=True)

BERT_MODEL = "bert-base-uncased"

MAX_LENGTH = 128

UNKNOWN_SPEAKER_ID = 1

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ==================================================
# 2. REAL-TIME EMOTION RECOGNITION CLASS
# ==================================================

class RealTimeEmotionRecognizer:

    def __init__(self):

        self.device = DEVICE

        print("\nUsing device:", self.device)

        # ==========================================
        # 3. LOAD TRAINED CHECKPOINT
        # ==========================================

        if not os.path.exists(CHECKPOINT_PATH):

            raise FileNotFoundError(
                "Trained model not found. "
                "Run train.py first."
            )

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=self.device,
            weights_only=True
        )

        # Load model configuration
        self.model_config = checkpoint[
            "model_config"
        ]

        # Load speaker mapping
        self.speaker2id = checkpoint[
            "speaker2id"
        ]

        # Load emotion mapping
        self.emotion2id = checkpoint[
            "emotion2id"
        ]

        self.id2emotion = {
            idx: emotion
            for emotion, idx
            in self.emotion2id.items()
        }

        self.unknown_speaker_id = (
            self.speaker2id.get(
                "<UNK>",
                UNKNOWN_SPEAKER_ID
            )
        )

        # Case-insensitive speaker lookup
        self.speaker_lookup = {
            name.casefold(): idx
            for name, idx
            in self.speaker2id.items()
            if idx >= 2
        }

        # Initialize trained architecture
        self.model = SpeakerAwareGRU(
            **self.model_config
        ).to(self.device)

        # Load learned model weights
        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        print("\nTrained GRU model loaded!")

        print(
            "Best checkpoint epoch:",
            checkpoint["epoch"]
        )

        # ==========================================
        # 4. LOAD BERT TOKENIZER AND ENCODER
        # ==========================================

        print("\nLoading BERT tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            BERT_MODEL
        )

        print("Loading BERT encoder...")

        self.bert = AutoModel.from_pretrained(
            BERT_MODEL
        ).to(self.device)

        self.bert.eval()

        # Freeze BERT parameters
        for param in self.bert.parameters():

            param.requires_grad = False

        print("BERT loaded successfully!")

        # ==========================================
        # 5. INITIALIZE CONVERSATION MEMORY
        # ==========================================

        self.hidden_state = None

        self.conversation_history = []

        print("\nEmotion recognition system ready!")


    # ==============================================
    # 6. TEXT PREPROCESSING
    # ==============================================

    def preprocess_text(self, text):

        text = str(text).strip()

        # Normalize extra whitespace
        text = " ".join(text.split())

        if not text:

            raise ValueError(
                "Utterance cannot be empty."
            )

        return text


    # ==============================================
    # 7. EXTRACT BERT FEATURES
    # ==============================================

    @torch.inference_mode()
    def extract_text_features(self, text):

        text = self.preprocess_text(text)

        # Tokenize input utterance
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        # BERT forward propagation
        outputs = self.bert(**inputs)

        # Shape: (1, tokens, 768)
        token_embeddings = (
            outputs.last_hidden_state
        )

        # Attention mask
        attention_mask = inputs[
            "attention_mask"
        ]

        # Expand mask
        expanded_mask = (
            attention_mask
            .unsqueeze(-1)
            .expand(token_embeddings.size())
            .float()
        )

        # Sum valid token embeddings
        sum_embeddings = torch.sum(
            token_embeddings * expanded_mask,
            dim=1
        )

        # Count valid tokens
        sum_mask = torch.clamp(
            expanded_mask.sum(dim=1),
            min=1e-9
        )

        # Attention-mask mean pooling
        text_features = (
            sum_embeddings / sum_mask
        )

        # Shape: (1, 768)

        return text_features


    # ==============================================
    # 8. ENCODE SPEAKER
    # ==============================================

    def encode_speaker(self, speaker):

        speaker = str(speaker).strip()

        speaker_id = self.speaker_lookup.get(
            speaker.casefold(),
            self.unknown_speaker_id
        )

        return speaker_id


    # ==============================================
    # 9. REAL-TIME EMOTION PREDICTION
    # ==============================================

    @torch.inference_mode()
    def predict(self, speaker, text):

        # Clean input
        speaker = str(speaker).strip()

        if not speaker:

            speaker = "Unknown"

        text = self.preprocess_text(text)

        # ------------------------------------------
        # Step 1: Extract BERT text features
        # ------------------------------------------

        text_features = self.extract_text_features(
            text
        )

        # Shape: (1, 768)

        text_features = text_features.unsqueeze(1)

        # Shape: (1, 1, 768)

        # ------------------------------------------
        # Step 2: Encode speaker
        # ------------------------------------------

        speaker_id = self.encode_speaker(
            speaker
        )

        speaker_tensor = torch.tensor(
            [[speaker_id]],
            dtype=torch.long,
            device=self.device
        )

        # Shape: (1, 1)

        # ------------------------------------------
        # Step 3: Generate speaker embedding
        # ------------------------------------------

        speaker_features = (
            self.model.speaker_embedding(
                speaker_tensor
            )
        )

        # Shape: (1, 1, 32)

        # ------------------------------------------
        # Step 4: Concatenate features
        # ------------------------------------------

        fused_features = torch.cat(
            [
                text_features,
                speaker_features
            ],
            dim=-1
        )

        # Shape: (1, 1, 800)

        # ------------------------------------------
        # Step 5: GRU with previous context
        # ------------------------------------------

        gru_output, new_hidden_state = (
            self.model.gru(
                fused_features,
                self.hidden_state
            )
        )

        # GRU output: (1, 1, 128)
        # Hidden state: (1, 1, 128)

        # ------------------------------------------
        # Step 6: Apply dropout
        # ------------------------------------------

        gru_output = self.model.dropout(
            gru_output
        )

        # Dropout is disabled in evaluation mode

        # ------------------------------------------
        # Step 7: Generate emotion logits
        # ------------------------------------------

        logits = self.model.classifier(
            gru_output
        )

        # Shape: (1, 1, 7)

        logits = logits.squeeze(0).squeeze(0)

        # Shape: (7,)

        # ------------------------------------------
        # Step 8: Softmax probabilities
        # ------------------------------------------

        probabilities = torch.softmax(
            logits,
            dim=-1
        )

        # ------------------------------------------
        # Step 9: Predicted emotion
        # ------------------------------------------

        predicted_id = torch.argmax(
            probabilities
        ).item()

        predicted_emotion = self.id2emotion[
            predicted_id
        ]

        confidence = probabilities[
            predicted_id
        ].item()

        # ------------------------------------------
        # Step 10: Emotion probability dictionary
        # ------------------------------------------

        emotion_probabilities = {

            self.id2emotion[idx]:
                probabilities[idx].item()

            for idx in range(
                len(self.id2emotion)
            )
        }

        # ------------------------------------------
        # Step 11: Store prediction result
        # ------------------------------------------

        result = {

            "utterance_id":
                len(self.conversation_history),

            "speaker": speaker,

            "speaker_id": speaker_id,

            "known_speaker":
                speaker_id != self.unknown_speaker_id,

            "text": text,

            "predicted_emotion":
                predicted_emotion,

            "predicted_emotion_id":
                predicted_id,

            "confidence": confidence,

            "probabilities":
                emotion_probabilities
        }

        # ------------------------------------------
        # Step 12: Update conversation memory
        # ------------------------------------------

        self.hidden_state = (
            new_hidden_state.detach()
        )

        self.conversation_history.append(
            result
        )

        return result


    # ==============================================
    # 10. PREDICT A COMPLETE CONVERSATION
    # ==============================================

    def predict_conversation(
        self,
        conversation,
        reset=True
    ):

        if reset:

            self.reset_conversation()

        results = []

        for utterance in conversation:

            result = self.predict(
                speaker=utterance["speaker"],
                text=utterance["text"]
            )

            results.append(result)

        return results


    # ==============================================
    # 11. DISPLAY PREDICTION
    # ==============================================

    def display_prediction(self, result):

        print("\n" + "=" * 55)

        print(
            "Utterance:",
            result["utterance_id"] + 1
        )

        print("Speaker:", result["speaker"])

        print("Speaker ID:", result["speaker_id"])

        print("Text:", result["text"])

        if not result["known_speaker"]:

            print(
                "Speaker status: Unknown speaker"
            )

        print(
            "\nPredicted Emotion:",
            result["predicted_emotion"].upper()
        )

        print(
            f"Confidence: "
            f"{result['confidence'] * 100:.2f}%"
        )

        print("\nEmotion Probabilities:")

        sorted_probabilities = sorted(
            result["probabilities"].items(),
            key=lambda item: item[1],
            reverse=True
        )

        for emotion, probability in (
            sorted_probabilities
        ):

            bar = "#" * int(
                probability * 30
            )

            print(
                f"{emotion:10s} | "
                f"{bar:30s} | "
                f"{probability * 100:6.2f}%"
            )

        print(
            "\nConversation length:",
            len(self.conversation_history)
        )

        print("=" * 55)


    # ==============================================
    # 12. DISPLAY CONVERSATION HISTORY
    # ==============================================

    def show_history(self):

        if not self.conversation_history:

            print("\nNo conversation history.")

            return

        print("\n========== CONVERSATION HISTORY ==========")

        for result in self.conversation_history:

            print(
                f"\n[{result['utterance_id'] + 1}] "
                f"{result['speaker']}: "
                f"{result['text']}"
            )

            print(
                f"Emotion: "
                f"{result['predicted_emotion']} | "
                f"Confidence: "
                f"{result['confidence'] * 100:.2f}%"
            )


    # ==============================================
    # 13. RESET CONVERSATION
    # ==============================================

    def reset_conversation(self):

        self.hidden_state = None

        self.conversation_history = []

        print("\nConversation context reset.")


    # ==============================================
    # 14. SAVE CONVERSATION
    # ==============================================

    def save_conversation(self):

        if not self.conversation_history:

            print("\nNo conversation to save.")

            return

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        filename = (
            f"conversation_{timestamp}.json"
        )

        save_path = os.path.join(
            RESULTS_DIR,
            filename
        )

        data = {

            "timestamp": timestamp,

            "model": "SpeakerAwareGRU",

            "total_utterances":
                len(self.conversation_history),

            "conversation":
                self.conversation_history
        }

        with open(
            save_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                data,
                f,
                indent=4,
                ensure_ascii=False
            )

        print("\nConversation saved at:")

        print(save_path)

        return save_path


# ==================================================
# 15. INTERACTIVE COMMAND-LINE INTERFACE
# ==================================================

def main():

    recognizer = RealTimeEmotionRecognizer()

    print("\n" + "=" * 55)

    print("REAL-TIME CONVERSATIONAL EMOTION RECOGNITION")

    print("=" * 55)

    print("\nAvailable commands:")

    print("/history - Show conversation history")

    print("/reset   - Start a new conversation")

    print("/save    - Save conversation as JSON")

    print("/exit    - Exit the application")

    print("\nEnter a speaker name and utterance.")

    print(
        "Previous conversational context "
        "will be maintained automatically."
    )

    while True:

        try:

            speaker = input(
                "\nSpeaker: "
            ).strip()

            command = speaker.lower()

            # Exit
            if command == "/exit":

                print("\nExiting application.")

                break

            # Reset
            elif command == "/reset":

                recognizer.reset_conversation()

                continue

            # History
            elif command == "/history":

                recognizer.show_history()

                continue

            # Save
            elif command == "/save":

                recognizer.save_conversation()

                continue

            # Read utterance
            text = input(
                "Utterance: "
            ).strip()

            if not text:

                print("Please enter valid text.")

                continue

            # Predict emotion
            result = recognizer.predict(
                speaker,
                text
            )

            # Display prediction
            recognizer.display_prediction(
                result
            )

        except (KeyboardInterrupt, EOFError):

            print("\nApplication stopped.")

            break

        except Exception as e:

            print(f"\nError: {e}")


# ==================================================
# 16. EXECUTE APPLICATION
# ==================================================

if __name__ == "__main__":

    main()
