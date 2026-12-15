
"""
TASK 17 - DEEP LEARNING
BALANCED SIMPLE RECURRENT NEURAL NETWORK (RNN)

Dataset:
    Task 5 (Categorization)/news_categorized.csv

Pipeline:
    Data Cleaning
    -> Duplicate Removal
    -> Stratified 80/10/10 Split
    -> Training-only Vocabulary
    -> Tokenization and Padding
    -> Embedding
    -> Balanced Training Sampler
    -> Simple RNN
    -> Validation Macro F1 Model Selection
    -> Final Test Evaluation

Framework: PyTorch
"""

import os
import re
import json
import time
import random
import pickle

from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import (
    Dataset,
    DataLoader,
    WeightedRandomSampler
)

from torch.nn.utils.rnn import pack_padded_sequence

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.abspath(
    os.path.join(
        BASE_DIR,
        "..",
        "Task 5 (Categorization)",
        "news_categorized.csv"
    )
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "model_results",
    "rnn_balanced_results"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Text settings
VOCAB_SIZE = 30000
MAX_LENGTH = 200

# Model settings
EMBEDDING_DIM = 128
HIDDEN_SIZE = 128
DROPOUT = 0.30

# Training settings
BATCH_SIZE = 128
EPOCHS = 10
LEARNING_RATE = 0.001

# Early stopping
PATIENCE = 3

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

PAD_ID = 0
UNK_ID = 1

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("=" * 75)
print("TASK 17 - BALANCED SIMPLE RECURRENT NEURAL NETWORK")
print("=" * 75)

print("\nDevice:", DEVICE)
print("Input:", DATA_PATH)
print("Output:", OUTPUT_DIR)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print("Original shape:", df.shape)


# ============================================================
# 4. DATA CLEANING
# ============================================================

required_columns = [
    "title_clean",
    "content_clean",
    "category"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Missing required column: {column}"
        )


# Keep accepted records
if "validation_disposition" in df.columns:

    df = df[
        df["validation_disposition"]
        .astype(str)
        .str.upper()
        .str.strip() == "ACCEPT"
    ].copy()


# Clean text columns
df["title_clean"] = (
    df["title_clean"]
    .fillna("")
    .astype(str)
    .str.strip()
)

df["content_clean"] = (
    df["content_clean"]
    .fillna("")
    .astype(str)
    .str.strip()
)

df["category"] = (
    df["category"]
    .fillna("")
    .astype(str)
    .str.strip()
)


# Remove missing categories
df = df[
    df["category"] != ""
].copy()


# Remove rows with no usable text
df = df[
    (df["title_clean"] != "")
    | (df["content_clean"] != "")
].copy()


# Create normalized title for duplicate checking
df["_title_key"] = (
    df["title_clean"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)


# Remove duplicate non-empty titles
before_duplicates = len(df)

non_empty_titles = df["_title_key"] != ""

duplicate_mask = (
    non_empty_titles
    & df["_title_key"].duplicated(keep="first")
)

df = df[~duplicate_mask].copy()

duplicates_removed = before_duplicates - len(df)


# Combine title and article
df["text"] = (
    df["title_clean"]
    + " "
    + df["content_clean"]
).str.strip()


df = df[
    df["text"] != ""
].reset_index(drop=True)


print("\nData Cleaning Summary:")
print("Duplicate titles removed:", duplicates_removed)
print("Cleaned dataset shape:", df.shape)


# ============================================================
# 5. CLASS DISTRIBUTION
# ============================================================

print("\nOriginal Class Distribution:")

class_distribution = df["category"].value_counts()

print(class_distribution)

classes = sorted(df["category"].unique())

NUM_CLASSES = len(classes)

print("\nNumber of classes:", NUM_CLASSES)


if NUM_CLASSES < 2:

    raise ValueError(
        "At least two classes are required."
    )


# ============================================================
# 6. TEXT TOKENIZATION
# ============================================================

def tokenize(text):

    text = str(text).lower()

    return re.findall(
        r"[a-z0-9]+",
        text
    )


print("\nTokenizing text...")

df["tokens"] = df["text"].apply(tokenize)

df = df[
    df["tokens"].apply(len) > 0
].reset_index(drop=True)


# ============================================================
# 7. LABEL ENCODING
# ============================================================

label_to_id = {
    label: index
    for index, label in enumerate(classes)
}

id_to_label = {
    index: label
    for label, index in label_to_id.items()
}

df["label"] = df["category"].map(label_to_id)


# ============================================================
# 8. STRATIFIED 80/10/10 SPLIT
# ============================================================

X = df["tokens"].tolist()
y = df["label"].values

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=SEED,
    stratify=y_temp
)


print("\nDataset Split:")

print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))


# ============================================================
# 9. TRAINING VOCABULARY
# ============================================================

print("\nBuilding vocabulary using training data only...")

word_counter = Counter()

for tokens in X_train:

    word_counter.update(tokens)


vocab = {
    PAD_TOKEN: PAD_ID,
    UNK_TOKEN: UNK_ID
}

for word, count in word_counter.most_common(
    VOCAB_SIZE - 2
):

    if word not in vocab:

        vocab[word] = len(vocab)


print("Vocabulary size:", len(vocab))


# ============================================================
# 10. SEQUENCE ENCODING
# ============================================================

def encode_text(tokens):

    ids = [
        vocab.get(token, UNK_ID)
        for token in tokens[:MAX_LENGTH]
    ]

    if len(ids) == 0:

        ids = [UNK_ID]

    return ids


# ============================================================
# 11. PYTORCH DATASET
# ============================================================

class NewsDataset(Dataset):

    def __init__(self, texts, labels):

        self.sequences = [
            encode_text(tokens)
            for tokens in texts
        ]

        self.labels = [
            int(label)
            for label in labels
        ]

    def __len__(self):

        return len(self.labels)

    def __getitem__(self, index):

        return (
            self.sequences[index],
            self.labels[index]
        )


def collate_fn(batch):

    sequences, labels = zip(*batch)

    lengths = torch.tensor(
        [len(sequence) for sequence in sequences],
        dtype=torch.long
    )

    max_len = max(lengths).item()

    padded = torch.full(
        (len(sequences), max_len),
        PAD_ID,
        dtype=torch.long
    )

    for index, sequence in enumerate(sequences):

        padded[index, :len(sequence)] = torch.tensor(
            sequence,
            dtype=torch.long
        )

    labels = torch.tensor(
        labels,
        dtype=torch.long
    )

    return padded, lengths, labels


train_dataset = NewsDataset(
    X_train,
    y_train
)

val_dataset = NewsDataset(
    X_val,
    y_val
)

test_dataset = NewsDataset(
    X_test,
    y_test
)


# ============================================================
# 12. BALANCED TRAINING SAMPLER
# ============================================================

print("\nPreparing balanced training sampler...")

train_class_counts = np.bincount(
    y_train,
    minlength=NUM_CLASSES
)

print("\nTraining class distribution before balancing:")

for index, label in id_to_label.items():

    print(
        f"{label}: {train_class_counts[index]}"
    )


# Inverse-frequency sample weights
class_weights = 1.0 / np.maximum(
    train_class_counts,
    1
)

sample_weights = class_weights[y_train]

sample_weights = torch.as_tensor(
    sample_weights,
    dtype=torch.double
)


balanced_sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(train_dataset),
    replacement=True
)


print("\nBalanced sampler configured.")

print(
    "Expected sampling distribution: "
    "approximately equal across all classes."
)


# Training uses balanced sampling
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=balanced_sampler,
    collate_fn=collate_fn,
    num_workers=0
)


# Validation and test retain original distributions
val_loader = DataLoader(
    val_dataset,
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


# ============================================================
# 13. SIMPLE RNN ARCHITECTURE
# ============================================================

class SimpleRNNClassifier(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        hidden_size,
        num_classes,
        dropout
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=PAD_ID
        )

        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            nonlinearity="tanh",
            bidirectional=False
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            hidden_size,
            num_classes
        )

    def forward(self, x, lengths):

        embedded = self.embedding(x)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, hidden = self.rnn(packed)

        hidden = hidden[-1]

        hidden = self.dropout(hidden)

        output = self.fc(hidden)

        return output


model = SimpleRNNClassifier(
    vocab_size=len(vocab),
    embedding_dim=EMBEDDING_DIM,
    hidden_size=HIDDEN_SIZE,
    num_classes=NUM_CLASSES,
    dropout=DROPOUT
).to(DEVICE)


print("\nModel Architecture:")
print(model)


# ============================================================
# 14. LOSS AND OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-5
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=1
)


# ============================================================
# 15. TRAINING AND EVALUATION FUNCTION
# ============================================================

def run_epoch(loader, training=True):

    if training:

        model.train()

    else:

        model.eval()

    total_loss = 0.0

    all_predictions = []
    all_labels = []

    for inputs, lengths, labels in loader:

        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:

            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(
                inputs,
                lengths
            )

            loss = criterion(
                outputs,
                labels
            )

            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                optimizer.step()

        total_loss += (
            loss.item() * labels.size(0)
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

    average_loss = (
        total_loss / len(loader.dataset)
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return (
        average_loss,
        accuracy,
        macro_f1
    )


# ============================================================
# 16. MODEL TRAINING
# ============================================================

history = {
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": [],
    "val_macro_f1": []
}

best_val_macro_f1 = -1.0

best_epoch = 0

epochs_without_improvement = 0

best_model_path = os.path.join(
    OUTPUT_DIR,
    "best_rnn_model.pth"
)


print("\nStarting balanced RNN training...")

training_start = time.time()

for epoch in range(EPOCHS):

    epoch_start = time.time()

    train_loss, train_accuracy, train_macro_f1 = (
        run_epoch(
            train_loader,
            training=True
        )
    )

    val_loss, val_accuracy, val_macro_f1 = (
        run_epoch(
            val_loader,
            training=False
        )
    )

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    history["train_accuracy"].append(
        train_accuracy
    )

    history["val_accuracy"].append(
        val_accuracy
    )

    history["val_macro_f1"].append(
        val_macro_f1
    )

    scheduler.step(val_macro_f1)

    current_lr = optimizer.param_groups[0]["lr"]

    epoch_time = time.time() - epoch_start

    print(
        f"\nEpoch [{epoch + 1}/{EPOCHS}]"
        f"\nTrain Loss: {train_loss:.4f}"
        f"\nBalanced Train Accuracy: {train_accuracy:.4f}"
        f"\nValidation Loss: {val_loss:.4f}"
        f"\nValidation Accuracy: {val_accuracy:.4f}"
        f"\nValidation Macro F1: {val_macro_f1:.4f}"
        f"\nLearning Rate: {current_lr:.6f}"
        f"\nTime: {epoch_time:.2f}s"
    )

    # Select model using validation Macro F1
    if val_macro_f1 > best_val_macro_f1:

        best_val_macro_f1 = val_macro_f1

        best_epoch = epoch + 1

        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            best_model_path
        )

        print("Best model saved.")

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print(
            "\nEarly stopping triggered."
        )

        break


training_time = time.time() - training_start

print("\nTraining completed.")

print(
    f"Total training time: "
    f"{training_time:.2f} seconds"
)

print("Best epoch:", best_epoch)

print(
    "Best validation Macro F1:",
    round(best_val_macro_f1, 4)
)


# ============================================================
# 17. LOAD BEST MODEL
# ============================================================

model.load_state_dict(
    torch.load(
        best_model_path,
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()


# ============================================================
# 18. FINAL TEST EVALUATION
# ============================================================

print("\nEvaluating best model on original test data...")

test_predictions = []
test_actual = []

test_start = time.time()

with torch.no_grad():

    for inputs, lengths, labels in test_loader:

        inputs = inputs.to(DEVICE)

        outputs = model(
            inputs,
            lengths
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        test_predictions.extend(
            predictions.cpu().numpy()
        )

        test_actual.extend(
            labels.numpy()
        )


test_time = time.time() - test_start


# ============================================================
# 19. CLASSIFICATION METRICS
# ============================================================

accuracy = accuracy_score(
    test_actual,
    test_predictions
)

precision_macro = precision_score(
    test_actual,
    test_predictions,
    average="macro",
    zero_division=0
)

recall_macro = recall_score(
    test_actual,
    test_predictions,
    average="macro",
    zero_division=0
)

f1_macro = f1_score(
    test_actual,
    test_predictions,
    average="macro",
    zero_division=0
)

precision_weighted = precision_score(
    test_actual,
    test_predictions,
    average="weighted",
    zero_division=0
)

recall_weighted = recall_score(
    test_actual,
    test_predictions,
    average="weighted",
    zero_division=0
)

f1_weighted = f1_score(
    test_actual,
    test_predictions,
    average="weighted",
    zero_division=0
)


print("\n" + "=" * 75)
print("BALANCED RNN - FINAL TEST RESULTS")
print("=" * 75)

print(f"Accuracy:           {accuracy:.4f}")
print(f"Macro Precision:    {precision_macro:.4f}")
print(f"Macro Recall:       {recall_macro:.4f}")
print(f"Macro F1:           {f1_macro:.4f}")

print(f"Weighted Precision: {precision_weighted:.4f}")
print(f"Weighted Recall:    {recall_weighted:.4f}")
print(f"Weighted F1:        {f1_weighted:.4f}")


# ============================================================
# 20. CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    test_actual,
    test_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=classes,
    zero_division=0
)

print("\nClassification Report:")
print(report)


with open(
    os.path.join(
        OUTPUT_DIR,
        "classification_report.txt"
    ),
    "w",
    encoding="utf-8"
) as file:

    file.write(report)


# ============================================================
# 21. SAVE METRICS
# ============================================================

metrics = {

    "Model": "Balanced Simple RNN",

    "Accuracy": float(accuracy),

    "Macro_Precision": float(precision_macro),

    "Macro_Recall": float(recall_macro),

    "Macro_F1": float(f1_macro),

    "Weighted_Precision": float(precision_weighted),

    "Weighted_Recall": float(recall_weighted),

    "Weighted_F1": float(f1_weighted),

    "Best_Epoch": int(best_epoch),

    "Best_Validation_Macro_F1": float(
        best_val_macro_f1
    ),

    "Training_Time_Seconds": float(training_time),

    "Test_Time_Seconds": float(test_time),

    "Vocabulary_Size": len(vocab),

    "Embedding_Dimension": EMBEDDING_DIM,

    "Hidden_Size": HIDDEN_SIZE,

    "Dropout": DROPOUT,

    "Batch_Size": BATCH_SIZE,

    "Max_Sequence_Length": MAX_LENGTH,

    "Training_Samples": len(train_dataset),

    "Validation_Samples": len(val_dataset),

    "Testing_Samples": len(test_dataset),

    "Training_Sampling": "Inverse-frequency WeightedRandomSampler",

    "Class_Names": classes,

    "Original_Class_Distribution": {
        str(k): int(v)
        for k, v in class_distribution.items()
    }
}


with open(
    os.path.join(
        OUTPUT_DIR,
        "metrics.json"
    ),
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# ============================================================
# 22. SAVE MODEL CONFIGURATION
# ============================================================

config = {

    "model": "Simple RNN",

    "vocab_size": len(vocab),

    "embedding_dim": EMBEDDING_DIM,

    "hidden_size": HIDDEN_SIZE,

    "num_classes": NUM_CLASSES,

    "max_length": MAX_LENGTH,

    "dropout": DROPOUT,

    "classes": classes,

    "best_epoch": best_epoch,

    "seed": SEED
}


with open(
    os.path.join(
        OUTPUT_DIR,
        "model_config.json"
    ),
    "w"
) as file:

    json.dump(
        config,
        file,
        indent=4
    )


# ============================================================
# 23. SAVE VOCABULARY AND LABEL MAPPING
# ============================================================

with open(
    os.path.join(
        OUTPUT_DIR,
        "vocabulary.pkl"
    ),
    "wb"
) as file:

    pickle.dump(
        vocab,
        file
    )


with open(
    os.path.join(
        OUTPUT_DIR,
        "label_mapping.json"
    ),
    "w"
) as file:

    json.dump(
        {
            "label_to_id": label_to_id,
            "id_to_label": id_to_label
        },
        file,
        indent=4
    )


# ============================================================
# 24. SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(history)

history_df.insert(
    0,
    "Epoch",
    range(1, len(history_df) + 1)
)

history_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "training_history.csv"
    ),
    index=False
)


# ============================================================
# 25. LOSS CURVE
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    range(1, len(history["train_loss"]) + 1),
    history["train_loss"],
    label="Training Loss"
)

plt.plot(
    range(1, len(history["val_loss"]) + 1),
    history["val_loss"],
    label="Validation Loss"
)

plt.title("Balanced Simple RNN - Loss Curve")

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "loss_curve.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 26. ACCURACY CURVE
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    range(1, len(history["train_accuracy"]) + 1),
    history["train_accuracy"],
    label="Balanced Training Accuracy"
)

plt.plot(
    range(1, len(history["val_accuracy"]) + 1),
    history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Balanced Simple RNN - Accuracy Curve")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "accuracy_curve.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 27. MACRO F1 CURVE
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    range(1, len(history["val_macro_f1"]) + 1),
    history["val_macro_f1"],
    label="Validation Macro F1"
)

plt.title("Balanced Simple RNN - Validation Macro F1")

plt.xlabel("Epoch")
plt.ylabel("Macro F1")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "macro_f1_curve.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 28. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    test_actual,
    test_predictions,
    labels=list(range(NUM_CLASSES))
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
)

fig, ax = plt.subplots(figsize=(10, 8))

disp.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45,
    colorbar=False
)

plt.title("Balanced Simple RNN - Confusion Matrix")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "confusion_matrix.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 29. SAVE TEST PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame({

    "Actual_Category": [
        id_to_label[int(x)]
        for x in test_actual
    ],

    "Predicted_Category": [
        id_to_label[int(x)]
        for x in test_predictions
    ],

    "Correct": [
        int(a) == int(p)
        for a, p in zip(
            test_actual,
            test_predictions
        )
    ]

})


prediction_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "test_predictions.csv"
    ),
    index=False
)


# ============================================================
# 30. SAVE TEST CLASS DISTRIBUTION
# ============================================================

test_distribution = pd.Series(
    test_actual
).value_counts().sort_index()

distribution_df = pd.DataFrame({

    "Category": classes,

    "Test_Samples": [
        int(test_distribution.get(i, 0))
        for i in range(NUM_CLASSES)
    ]

})

distribution_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "test_class_distribution.csv"
    ),
    index=False
)


# ============================================================
# 31. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("TASK 17 - BALANCED RNN COMPLETED")
print("=" * 75)

print(f"\nTest Accuracy: {accuracy:.4f}")

print(f"Macro Precision: {precision_macro:.4f}")

print(f"Macro Recall: {recall_macro:.4f}")

print(f"Macro F1: {f1_macro:.4f}")

print(f"Weighted F1: {f1_weighted:.4f}")

print(f"Best Epoch: {best_epoch}")

print(
    f"Training Time: {training_time:.2f} seconds"
)

print("\nSaved Results:")

for filename in sorted(
    os.listdir(OUTPUT_DIR)
):

    print(" -", filename)


print("\nOutput Directory:")
print(os.path.abspath(OUTPUT_DIR))

print("\nBALANCED RNN EXPERIMENT COMPLETED SUCCESSFULLY!")

print("=" * 75)
