"""
DisasterIQ — Interface 1: Model Training Pipeline
==================================================
Trains a disaster classification model on labeled dataset.
Supports:  RoBERTa (best) | BERT | LSTM+Embeddings
Saves:     model_store/model.pkl  (sklearn pipeline wrapper)
           model_store/metrics.json
           model_store/label_encoder.pkl

Dataset format (CSV or JSON):
  CSV:  text,label
        "flood water rising fast",flood
  JSON: [{"text": "...", "label": "flood"}, ...]

Labels supported:
  flood | fire | injury | earthquake | cyclone | storm | normal | accident | crime | violence | wildfire | other

Usage:
  python train.py --data dataset.csv --model roberta
  python train.py --data dataset.json --model lstm
  python train.py --data dataset.csv --model bert --epochs 3
"""

import os, json, pickle, argparse, logging, warnings
import re, numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("DisasterIQ-Train")

MODEL_STORE = Path(__file__).parent / "model_store"
MODEL_STORE.mkdir(exist_ok=True)

# ── Label definitions ──────────────────────────────────────────
VALID_LABELS = {"flood","fire","injury","earthquake","cyclone","normal",
                "accident","crime","storm","landslide","tsunami","violence","wildfire","other"}

DEPARTMENT_MAP = {
    "flood":       "Disaster Management Department",
    "earthquake":  "Emergency Response Team",
    "cyclone":     "Emergency Response Team",
    "storm":       "Emergency Response Team",
    "tsunami":     "Emergency Response Team",
    "landslide":   "Emergency Response Team",
    "fire":        "Fire Department",
    "injury":      "Hospital",
    "accident":    "Hospital",
    "crime":       "Police Department",
    "violence":    "Police Department",
    "normal":      "No Department — No Emergency",
}

# ── Text Preprocessing ─────────────────────────────────────────
def clean_text(text: str) -> str:
    """Step 2: Preprocessing — clean, lowercase, normalize."""
    text = str(text)
    text = re.sub(r'http\S+|www\S+', '', text)          # remove URLs
    text = re.sub(r'@\w+|#\w+', '', text)               # remove mentions/hashtags
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)         # remove special chars
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)                     # normalize spaces
    return text

# ── Data Loading ───────────────────────────────────────────────
def load_dataset(path: str):
    """Step 1: Accept dataset with {text, label} format."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix == ".csv":
        import pandas as pd
        df = pd.read_csv(path)
        texts  = df["text"].astype(str).tolist()
        labels = df["label"].astype(str).str.lower().tolist()
    elif path.suffix == ".json":
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, list):
            texts  = [d["text"] for d in data]
            labels = [d["label"].lower() for d in data]
        else:
            raise ValueError("JSON must be a list of {text, label} objects")
    else:
        raise ValueError("Dataset must be .csv or .json")

    texts  = [clean_text(t) for t in texts]
    valid  = [(t, l) for t, l in zip(texts, labels) if l in VALID_LABELS and len(t) > 3]
    log.info(f"Loaded {len(valid)} valid samples from {path.name}")
    return [v[0] for v in valid], [v[1] for v in valid]


# ══════════════════════════════════════════════════════════════
# MODEL OPTION A: RoBERTa (best accuracy, needs transformers)
# ══════════════════════════════════════════════════════════════
class RoBERTaClassifier:
    def __init__(self, num_labels, model_name="roberta-base"):
        try:
            from transformers import RobertaTokenizer, RobertaForSequenceClassification
            import torch
            self.tokenizer = RobertaTokenizer.from_pretrained(model_name)
            self.model     = RobertaForSequenceClassification.from_pretrained(
                                 model_name, num_labels=num_labels)
            self.torch = torch
            self.ok = True
        except Exception as e:
            log.warning(f"RoBERTa unavailable ({e}), falling back to TF-IDF+SVM")
            self.ok = False

    def fit(self, texts, labels, label_encoder, epochs=3):
        if not self.ok:
            return self._fit_fallback(texts, labels, label_encoder)
        from torch.utils.data import DataLoader, Dataset
        from transformers import AdamW
        import torch

        log.info(f"Training RoBERTa for {epochs} epoch(s) ...")

        class TextDataset(Dataset):
            def __init__(self, texts, labels, tokenizer, le):
                self.enc = tokenizer(texts, padding=True, truncation=True,
                                     max_length=128, return_tensors="pt")
                self.labels = torch.tensor(le.transform(labels))
            def __len__(self): return len(self.labels)
            def __getitem__(self, i):
                return {k: v[i] for k, v in self.enc.items()}, self.labels[i]

        ds     = TextDataset(texts, labels, self.tokenizer, label_encoder)
        loader = DataLoader(ds, batch_size=16, shuffle=True)
        optim  = AdamW(self.model.parameters(), lr=2e-5)
        self.model.train()
        for ep in range(epochs):
            total_loss, correct, total = 0, 0, 0
            for batch_enc, batch_labels in loader:
                optim.zero_grad()
                out  = self.model(**batch_enc, labels=batch_labels)
                out.loss.backward()
                optim.step()
                total_loss += out.loss.item()
                preds = out.logits.argmax(-1)
                correct += (preds == batch_labels).sum().item()
                total   += len(batch_labels)
            acc = correct/total
            log.info(f"  Epoch {ep+1}/{epochs}  loss={total_loss/len(loader):.4f}  acc={acc:.4f}")
        self.label_encoder = label_encoder
        return self

    def predict_proba(self, texts):
        import torch
        if not self.ok:
            return self._predict_proba_fallback(texts)
        enc  = self.tokenizer(texts, padding=True, truncation=True,
                              max_length=128, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(**enc).logits
        probs = torch.softmax(logits, dim=-1).numpy()
        return probs

    def _fit_fallback(self, texts, labels, label_encoder):
        from sklearn.pipeline import Pipeline
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        log.info("Training TF-IDF + Logistic Regression fallback ...")
        self.pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=30000)),
            ("clf",   LogisticRegression(max_iter=300, C=2.0, multi_class="multinomial")),
        ])
        self.pipe.fit(texts, label_encoder.transform(labels))
        self.label_encoder = label_encoder
        self.ok = False
        return self

    def _predict_proba_fallback(self, texts):
        return self.pipe.predict_proba(texts)


# ══════════════════════════════════════════════════════════════
# MODEL OPTION B: Sentence-Embedding + sklearn classifier
# (Best for offline / low-RAM — uses existing SBERT model)
# ══════════════════════════════════════════════════════════════
class SemanticClassifier:
    """
    Uses sentence-transformers to encode text into embeddings,
    then trains a multi-class LogisticRegression on top.
    This integrates directly with the existing semantic pipeline.
    """
    def __init__(self):
        try:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
            self.ok = True
            log.info("SemanticClassifier: using all-MiniLM-L6-v2")
        except ImportError:
            self.ok = False

    def fit(self, texts, labels, label_encoder, **kwargs):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import LabelEncoder

        self.label_encoder = label_encoder
        log.info("Encoding training texts with sentence-transformers ...")
        if self.ok:
            X = self.encoder.encode(texts, show_progress_bar=True, batch_size=32)
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.tfidf = TfidfVectorizer(ngram_range=(1,2), max_features=20000)
            X = self.tfidf.fit_transform(texts).toarray()

        y = label_encoder.transform(labels)
        self.clf = LogisticRegression(max_iter=500, C=3.0, multi_class="multinomial",
                                      solver="lbfgs")
        log.info("Training classifier head ...")
        self.clf.fit(X, y)
        log.info("✓ SemanticClassifier trained")
        return self

    def predict_proba(self, texts):
        if self.ok:
            X = self.encoder.encode(texts, show_progress_bar=False)
        else:
            X = self.tfidf.transform(texts).toarray()
        return self.clf.predict_proba(X)


# ══════════════════════════════════════════════════════════════
# MODEL OPTION C: BiLSTM (PyTorch, medium complexity)
# ══════════════════════════════════════════════════════════════
class LSTMClassifier:
    def __init__(self, num_labels):
        self.num_labels = num_labels
        try:
            import torch
            self.torch = torch
            self.ok = True
        except ImportError:
            self.ok = False

    def _tokenize(self, texts):
        if not hasattr(self, "vocab"):
            self.vocab = {"<pad>": 0, "<unk>": 1}
        seqs = []
        for t in texts:
            ids = []
            for w in t.split()[:64]:
                if w not in self.vocab:
                    self.vocab[w] = len(self.vocab)
                ids.append(self.vocab.get(w, 1))
            seqs.append(ids)
        # pad
        maxlen = max(len(s) for s in seqs)
        return [[0]*(maxlen-len(s)) + s for s in seqs]

    def fit(self, texts, labels, label_encoder, epochs=5):
        if not self.ok:
            log.warning("PyTorch unavailable — using fallback")
            return SemanticClassifier().fit(texts, labels, label_encoder)
        import torch, torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader

        self.label_encoder = label_encoder
        seqs   = self._tokenize(texts)
        y_vals = label_encoder.transform(labels)

        X = torch.tensor(seqs, dtype=torch.long)
        y = torch.tensor(y_vals, dtype=torch.long)

        embed_dim, hidden = 128, 256
        vocab_size = len(self.vocab)

        class BiLSTM(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                self.lstm  = nn.LSTM(embed_dim, hidden, batch_first=True,
                                     bidirectional=True, num_layers=2, dropout=0.3)
                self.drop  = nn.Dropout(0.4)
                self.fc    = nn.Linear(hidden*2, num_labels)
            def forward(self, x):
                e = self.embed(x)
                _, (h, _) = self.lstm(e)
                h = torch.cat([h[-2], h[-1]], dim=1)
                return self.fc(self.drop(h))

        self.net   = BiLSTM()
        optim      = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        criterion  = nn.CrossEntropyLoss()
        ds         = TensorDataset(X, y)
        loader     = DataLoader(ds, batch_size=32, shuffle=True)

        log.info(f"Training BiLSTM for {epochs} epoch(s) ...")
        self.net.train()
        for ep in range(epochs):
            total_loss, correct, total = 0, 0, 0
            for xb, yb in loader:
                optim.zero_grad()
                out  = self.net(xb)
                loss = criterion(out, yb)
                loss.backward(); optim.step()
                total_loss += loss.item()
                correct += (out.argmax(1) == yb).sum().item()
                total   += len(yb)
            log.info(f"  Epoch {ep+1}/{epochs}  loss={total_loss/len(loader):.4f}  acc={correct/total:.4f}")
        self.net.eval()
        return self

    def predict_proba(self, texts):
        import torch, torch.nn.functional as F
        seqs = self._tokenize(texts)
        X    = torch.tensor(seqs, dtype=torch.long)
        with torch.no_grad():
            logits = self.net(X)
        return F.softmax(logits, dim=-1).numpy()


# ══════════════════════════════════════════════════════════════
# TRAINING ORCHESTRATOR
# ══════════════════════════════════════════════════════════════
def compute_metrics(y_true, y_pred, labels):
    from sklearn.metrics import (precision_score, recall_score,
                                  f1_score, accuracy_score, classification_report)
    return {
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "f1_score":  round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "per_class": classification_report(y_true, y_pred, target_names=labels, output_dict=True),
    }

def train(data_path: str, model_type: str = "semantic", epochs: int = 5, test_split: float = 0.2):
    """Main training function — Steps 1-4."""
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split

    # Step 1+2: Load and preprocess
    texts, labels = load_dataset(data_path)
    log.info(f"Label distribution: { {l: labels.count(l) for l in set(labels)} }")

    # Encode labels
    le = LabelEncoder()
    le.fit(labels)
    label_names = le.classes_.tolist()
    log.info(f"Classes: {label_names}")

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_split, random_state=42, stratify=labels
    )

    # Step 3: Select and train model
    model_type = model_type.lower()
    if model_type == "roberta":
        classifier = RoBERTaClassifier(len(label_names))
    elif model_type in ("lstm", "bilstm"):
        classifier = LSTMClassifier(len(label_names))
    else:  # "semantic" or "bert"
        classifier = SemanticClassifier()

    classifier.fit(X_train, y_train, le, epochs=epochs)

    # Evaluate
    proba  = classifier.predict_proba(X_test)
    y_pred_idx = np.argmax(proba, axis=1)
    y_pred = le.inverse_transform(y_pred_idx)
    metrics = compute_metrics(y_test, y_pred, label_names)

    log.info(f"\n{'='*50}")
    log.info(f"  TRAINING COMPLETE")
    log.info(f"  Model type  : {model_type}")
    log.info(f"  Accuracy    : {metrics['accuracy']*100:.2f}%")
    log.info(f"  Precision   : {metrics['precision']*100:.2f}%")
    log.info(f"  Recall      : {metrics['recall']*100:.2f}%")
    log.info(f"  F1 Score    : {metrics['f1_score']*100:.2f}%")
    log.info(f"{'='*50}\n")

    # Step 4: Save model + metrics
    bundle = {
        "classifier":    classifier,
        "label_encoder": le,
        "label_names":   label_names,
        "model_type":    model_type,
        "department_map": DEPARTMENT_MAP,
    }
    model_path   = MODEL_STORE / "model.pkl"
    metrics_path = MODEL_STORE / "metrics.json"
    le_path      = MODEL_STORE / "label_encoder.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(bundle, f)
    with open(le_path, "wb") as f:
        pickle.dump(le, f)

    full_metrics = {**metrics, "model_type": model_type,
                    "num_classes": len(label_names),
                    "training_samples": len(X_train),
                    "test_samples": len(X_test),
                    "label_names": label_names}
    with open(metrics_path, "w") as f:
        json.dump(full_metrics, f, indent=2)

    log.info(f"✓ Saved: {model_path}")
    log.info(f"✓ Saved: {metrics_path}")
    return bundle, metrics


# ── Prediction function (Step 5) ──────────────────────────────
def predict(text: str, bundle: dict = None) -> dict:
    """
    Step 5: Prediction function.
    Input:  raw text string
    Output: {"predicted_label": "...", "confidence": 0.xx}
    Loads saved model if bundle not provided.
    """
    if bundle is None:
        model_path = MODEL_STORE / "model.pkl"
        if not model_path.exists():
            return {"error": "No trained model found. Run train.py first."}
        with open(model_path, "rb") as f:
            bundle = pickle.load(f)

    classifier = bundle["classifier"]
    le         = bundle["label_encoder"]
    text_clean = clean_text(text)
    proba      = classifier.predict_proba([text_clean])[0]
    idx        = int(np.argmax(proba))
    label      = le.inverse_transform([idx])[0]
    confidence = float(round(proba[idx], 4))

    return {
        "predicted_label": label,
        "confidence":      confidence,
        "all_scores":      {le.inverse_transform([i])[0]: round(float(p), 4)
                            for i, p in enumerate(proba)},
        "department":      DEPARTMENT_MAP.get(label, "General Emergency Services"),
    }


# ── Demo dataset generator (if no real data) ──────────────────
def generate_demo_dataset(path="demo_dataset.csv"):
    """Generates a small demo CSV dataset for testing the pipeline."""
    import csv
    samples = [
        # flood
        ("flood water is rising rapidly and people are trapped",    "flood"),
        ("heavy rain has caused massive flooding in the city",      "flood"),
        ("river overflowing banks homes being evacuated",           "flood"),
        ("baadh aayi hai bahut tez pani badh raha hai",             "flood"),
        # fire
        ("huge fire broke out in the building people running",      "fire"),
        ("forest fire spreading fast near residential area",        "fire"),
        ("aag lagi hai factory mein koi phansa hai",                "fire"),
        ("smoke visible from miles building engulfed in flames",    "fire"),
        # earthquake
        ("earthquake shook the city buildings collapsing",          "earthquake"),
        ("bhukamp aa gaya delhi mein log phanse hain",              "earthquake"),
        ("strong tremors felt structures damaged people injured",    "earthquake"),
        ("aftershocks continuing after major quake this morning",   "earthquake"),
        # cyclone
        ("cyclone making landfall wind speeds dangerous evacuate",  "cyclone"),
        ("toofan aa raha hai coastal areas under alert",            "cyclone"),
        ("hurricane warning issued residents asked to move inland", "cyclone"),
        # injury / accident
        ("road accident on highway multiple people injured badly",  "injury"),
        ("car crash overturned passengers need medical help",       "accident"),
        ("man fell from building critically injured needs hospital", "injury"),
        ("bus collision many injured ambulance needed urgently",    "accident"),
        # crime / violence
        ("robbery at gunpoint help needed police emergency",        "crime"),
        ("violent attack ongoing people hiding call police",        "crime"),
        ("theft happening right now suspect fleeing scene",         "crime"),
        # cyclone
        ("cyclone making landfall high winds flooding coastal areas evacuate now", "cyclone"),
        ("toofan aa raha hai coastal areas under red alert very dangerous",         "cyclone"),
        ("typhoon category 4 devastating winds rooftops flying people sheltering",  "cyclone"),
        # normal
        ("the weather is nice today going for a walk",              "normal"),
        ("had a great lunch everything is fine here",               "normal"),
        ("traffic is slow but no accidents just delay",             "normal"),
        ("my presentation went well team is happy",                 "normal"),
    ]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        w.writerows(samples)
    log.info(f"✓ Demo dataset written to {path} ({len(samples)} samples)")
    return path


# ── CLI ────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DisasterIQ Model Trainer")
    parser.add_argument("--data",   default="demo", help="Path to CSV/JSON dataset, or 'demo' to generate one")
    parser.add_argument("--model",  default="semantic", choices=["semantic","roberta","lstm","bert"],
                        help="Model type (default: semantic)")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs (LSTM/RoBERTa)")
    parser.add_argument("--predict", default=None, help="Quick prediction test after training")
    args = parser.parse_args()

    data_path = args.data
    if data_path == "demo":
        data_path = generate_demo_dataset(str(MODEL_STORE / "demo_dataset.csv"))

    bundle, metrics = train(data_path, args.model, args.epochs)

    print(f"\n{'='*55}")
    print(f"  MODEL TRAINED SUCCESSFULLY")
    print(f"  Accuracy : {metrics['accuracy']*100:.1f}%")
    print(f"  F1 Score : {metrics['f1_score']*100:.1f}%")
    print(f"  Saved to : backend/model_store/model.pkl")
    print(f"{'='*55}\n")

    # Quick test
    test_inputs = [
        "massive earthquake struck the city buildings are falling",
        "flood water rising rapidly near the river",
        "fire broke out in the market area help needed",
        "going to buy groceries nothing happening",
        "road accident on highway injured person needs hospital",
    ]
    print("Quick prediction tests:")
    for t in test_inputs:
        r = predict(t, bundle)
        print(f"  [{r['predicted_label'].upper():12s}  {r['confidence']*100:.0f}%]  {t[:55]}")

    if args.predict:
        r = predict(args.predict, bundle)
        print(f"\nCustom input prediction:\n  {json.dumps(r, indent=2)}")
