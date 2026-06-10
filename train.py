# ===============================
# STEP 0: IMPORT LIBRARIES
# ===============================

import pandas as pd
import numpy as np
import re
import pickle
import json
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

# ===============================
# STEP 1: LOAD DATASET
# ===============================

data = pd.read_csv("news.csv")

print("Dataset Preview:")
print(data.head())

print("\nLabel Distribution:")
print(data["label"].value_counts())

# ===============================
# STEP 2: LABEL ENCODING
# ===============================

data["label"] = data["label"].map({
    "FAKE": 0,
    "REAL": 1
})

# ===============================
# STEP 3: TEXT CLEANING
# ===============================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)
    return text

data["text"] = data["text"].apply(clean_text)

print("\nText Cleaning Completed")

# ===============================
# STEP 4: TOKENIZATION & PADDING
# ===============================

tokenizer = Tokenizer(num_words=5000)

tokenizer.fit_on_texts(data["text"])

sequences = tokenizer.texts_to_sequences(
    data["text"]
)

X = pad_sequences(
    sequences,
    maxlen=300
)

y = data["label"].values

# Save tokenizer

with open(
    "tokenizer/tokenizer.pkl",
    "wb"
) as f:

    pickle.dump(
        tokenizer,
        f
    )

print("\nTokenizer Saved")

# ===============================
# STEP 5: TRAIN TEST SPLIT
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTrain/Test Split Done")

print("X_train:", X_train.shape)
print("X_test :", X_test.shape)

# ===============================
# STEP 6: BUILD LSTM MODEL
# ===============================

model = Sequential()

model.add(
    Embedding(
        input_dim=5000,
        output_dim=128,
        input_length=300
    )
)

model.add(
    LSTM(128)
)

model.add(
    Dropout(0.5)
)

model.add(
    Dense(
        1,
        activation="sigmoid"
    )
)

model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

print("\nModel Summary")

model.summary()

# ===============================
# STEP 7: TRAIN MODEL
# ===============================

history = model.fit(
    X_train,
    y_train,
    epochs=2,
    batch_size=64,
    validation_data=(X_test, y_test)
)

# ===============================
# STEP 8: EVALUATE MODEL
# ===============================

predictions = model.predict(
    X_test
)

predictions = (
    predictions > 0.5
).astype(int).flatten()

accuracy = accuracy_score(
    y_test,
    predictions
)

precision = precision_score(
    y_test,
    predictions
)

recall = recall_score(
    y_test,
    predictions
)

f1 = f1_score(
    y_test,
    predictions
)

print("\n========== MODEL METRICS ==========\n")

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

# ===============================
# STEP 9: CONFUSION MATRIX
# ===============================

cm = confusion_matrix(
    y_test,
    predictions
)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(6, 5))

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title(
    "Confusion Matrix"
)

plt.colorbar()

plt.xlabel(
    "Predicted"
)

plt.ylabel(
    "Actual"
)

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    "model/confusion_matrix.png"
)

plt.close()

print(
    "\nConfusion Matrix Saved"
)

# ===============================
# STEP 10: SAVE METRICS
# ===============================

metrics = {
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1)
}

with open(
    "model/metrics.json",
    "w"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )

print(
    "\nMetrics Saved Successfully"
)

# ===============================
# STEP 11: SAVE MODEL
# ===============================

model.save(
    "model/fake_news_lstm.h5"
)

print(
    "\nModel Saved Successfully"
)

print(
    "\nFiles Generated:"
)

print(
    "model/fake_news_lstm.h5"
)

print(
    "model/metrics.json"
)

print(
    "model/confusion_matrix.png"
)

print(
    "tokenizer/tokenizer.pkl"
)