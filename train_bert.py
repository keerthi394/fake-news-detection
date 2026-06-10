import pandas as pd
import torch
import json

from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from tqdm import tqdm

# =====================================
# LOAD DATA
# =====================================

data = pd.read_csv("news.csv")

data["label"] = data["label"].map({
    "FAKE": 0,
    "REAL": 1
})

texts = data["text"].astype(str).tolist()
labels = data["label"].tolist()

# =====================================
# TRAIN / VALIDATION SPLIT
# =====================================

X_train, X_val, y_train, y_val = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# =====================================
# TOKENIZER
# =====================================

tokenizer = BertTokenizer.from_pretrained(
    "bert-base-uncased"
)

# =====================================
# DATASET CLASS
# =====================================

class NewsDataset(Dataset):

    def __init__(self, texts, labels):

        self.texts = texts
        self.labels = labels

    def __len__(self):

        return len(self.texts)

    def __getitem__(self, idx):

        encoding = tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=256,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                self.labels[idx],
                dtype=torch.long
            )
        }

# =====================================
# DATA LOADERS
# =====================================

train_dataset = NewsDataset(
    X_train,
    y_train
)

val_dataset = NewsDataset(
    X_val,
    y_val
)

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8
)

# =====================================
# DEVICE
# =====================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print(f"\nUsing device: {device}")

# =====================================
# MODEL
# =====================================

model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2
)

model.to(device)

optimizer = AdamW(
    model.parameters(),
    lr=2e-5
)

# =====================================
# TRAINING
# =====================================

epochs = 3

print("\nStarting Training...\n")

for epoch in range(epochs):

    model.train()

    loop = tqdm(
        train_loader,
        desc=f"Epoch {epoch+1}/{epochs}"
    )

    total_loss = 0

    for batch in loop:

        optimizer.zero_grad()

        input_ids = batch["input_ids"].to(device)

        attention_mask = batch[
            "attention_mask"
        ].to(device)

        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        loop.set_postfix(
            loss=loss.item()
        )

    avg_loss = total_loss / len(train_loader)

    print(
        f"\nEpoch {epoch+1} Loss: {avg_loss:.4f}"
    )

# =====================================
# VALIDATION
# =====================================

print("\nRunning Validation...\n")

model.eval()

predictions = []
actuals = []

with torch.no_grad():

    for batch in tqdm(val_loader):

        input_ids = batch[
            "input_ids"
        ].to(device)

        attention_mask = batch[
            "attention_mask"
        ].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        preds = torch.argmax(
            outputs.logits,
            dim=1
        )

        predictions.extend(
            preds.cpu().numpy()
        )

        actuals.extend(
            batch["labels"].numpy()
        )

# =====================================
# METRICS
# =====================================

accuracy = accuracy_score(
    actuals,
    predictions
)

precision = precision_score(
    actuals,
    predictions
)

recall = recall_score(
    actuals,
    predictions
)

f1 = f1_score(
    actuals,
    predictions
)

print("\n========== RESULTS ==========\n")

print(
    f"Accuracy : {accuracy:.4f}"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall   : {recall:.4f}"
)

print(
    f"F1 Score : {f1:.4f}"
)

# =====================================
# CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    actuals,
    predictions
)

print("\nConfusion Matrix:\n")
print(cm)

# =====================================
# SAVE METRICS
# =====================================

metrics = {
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1)
}

with open(
    "bert_model_metrics.json",
    "w"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )

print(
    "\nMetrics saved to bert_model_metrics.json"
)

# =====================================
# SAVE MODEL
# =====================================

model.save_pretrained(
    "bert_model"
)

tokenizer.save_pretrained(
    "bert_model"
)

print(
    "\n✅ BERT model saved successfully in bert_model/"
)