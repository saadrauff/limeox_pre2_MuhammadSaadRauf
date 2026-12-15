
import os
import re
import json
import time
import pickle
import random
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")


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
    "lstm_fast_10_epochs_results"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Fast CPU-friendly settings
MAX_VOCAB_SIZE = 20000
MAX_LENGTH = 80

EMBEDDING_DIM = 48
HIDDEN_DIM = 48

DROPOUT = 0.30

BATCH_SIZE = 256
EPOCHS = 10

LEARNING_RATE = 0.001

EARLY_STOPPING_PATIENCE = 3

NUM_WORKERS = 0

PAD_ID = 0
UNK_ID = 1

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(
    min(4, os.cpu_count() or 1)
)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# ============================================================
# 3. TOKENIZATION
# ============================================================

def tokenize(text):

    return re.findall(
        r"[a-z0-9]+",
        str(text).lower()
    )


# ============================================================
# 4. NUMERICAL SEQUENCE PREPARATION
# ============================================================

def prepare_sequences(texts, vocabulary):

    sequences = []

    lengths = []

    for text in texts:

        tokens = tokenize(text)

        token_ids = [
            vocabulary.get(token, UNK_ID)
            for token in tokens[:MAX_LENGTH]
        ]

        if len(token_ids) == 0:
            token_ids = [UNK_ID]

        length = len(token_ids)

        token_ids += (
            [PAD_ID] * (MAX_LENGTH - length)
        )

        sequences.append(token_ids)

        lengths.append(length)

    return (
        torch.tensor(sequences, dtype=torch.long),
        torch.tensor(lengths, dtype=torch.long)
    )


# ============================================================
# 5. SIMPLE FAST LSTM MODEL
# ============================================================

class NewsLSTM(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        hidden_dim,
        num_classes,
        dropout
    ):

        super(NewsLSTM, self).__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=PAD_ID
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=False
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            hidden_dim,
            num_classes
        )

    def forward(self, inputs, lengths):

        embedded = self.embedding(inputs)

        # Process complete fixed-length batches
        output, _ = self.lstm(embedded)

        # Select output at the last real token
        batch_indices = torch.arange(
            inputs.size(0),
            device=inputs.device
        )

        last_indices = lengths.to(
            inputs.device
        ) - 1

        last_output = output[
            batch_indices,
            last_indices
        ]

        last_output = self.dropout(last_output)

        return self.fc(last_output)


# ============================================================
# 6. TRAINING FUNCTION
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    epoch
):

    model.train()

    total_loss = 0.0

    correct = 0
    total = 0

    start_time = time.time()

    total_batches = len(loader)

    for batch_index, (
        inputs,
        lengths,
        labels
    ) in enumerate(loader, start=1):

        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(inputs, lengths)

        loss = criterion(outputs, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        # Frequent progress updates
        if (
            batch_index % 25 == 0
            or batch_index == total_batches
        ):

            progress = (
                batch_index / total_batches
            ) * 100

            elapsed = (
                time.time() - start_time
            ) / 60

            print(
                f"Epoch {epoch}/{EPOCHS} | "
                f"Batch {batch_index}/{total_batches} | "
                f"Loss: {loss.item():.4f} | "
                f"Progress: {progress:.1f}% | "
                f"Time: {elapsed:.2f} min",
                flush=True
            )

    average_loss = total_loss / total_batches

    accuracy = correct / total

    return average_loss, accuracy


# ============================================================
# 7. EVALUATION FUNCTION
# ============================================================

def evaluate_model(
    model,
    loader,
    criterion,
    return_predictions=False
):

    model.eval()

    total_loss = 0.0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for inputs, lengths, labels in loader:

            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(inputs, lengths)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    average_loss = total_loss / len(loader)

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

    results = {
        "loss": average_loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }

    if return_predictions:

        return (
            results,
            np.array(all_labels),
            np.array(all_predictions)
        )

    return results


# ============================================================
# 8. MAIN PROGRAM
# ============================================================

def main():

    print("=" * 75)
    print("TASK 17 - FAST OPTIMIZED LSTM")
    print("=" * 75)

    print("\nDevice:", DEVICE)
    print("Input:", DATA_PATH)
    print("Output:", OUTPUT_DIR)

    print("\nOptimized settings:")
    print("Vocabulary:", MAX_VOCAB_SIZE)
    print("Sequence length:", MAX_LENGTH)
    print("Embedding:", EMBEDDING_DIM)
    print("Hidden units:", HIDDEN_DIM)
    print("Bidirectional: False")
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)
    print("Early stopping patience:", EARLY_STOPPING_PATIENCE)

    # --------------------------------------------------------
    # STEP 1: LOAD DATASET
    # --------------------------------------------------------

    print("\n[1/9] Loading dataset...")

    if not os.path.exists(DATA_PATH):

        raise FileNotFoundError(DATA_PATH)

    df = pd.read_csv(DATA_PATH)

    print("Original shape:", df.shape)

    required_columns = [
        "title_clean",
        "content_clean",
        "category"
    ]

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"Missing column: {column}"
            )

    # --------------------------------------------------------
    # STEP 2: CLEAN DATASET
    # --------------------------------------------------------

    print("\n[2/9] Cleaning dataset...")

    if "validation_disposition" in df.columns:

        df = df[
            df["validation_disposition"]
            .astype(str)
            .str.upper()
            .str.strip() == "ACCEPT"
        ].copy()

    df = df.dropna(
        subset=required_columns
    ).copy()

    df["category"] = (
        df["category"].astype(str).str.strip()
    )

    df["title_clean"] = (
        df["title_clean"].astype(str).str.strip()
    )

    df["content_clean"] = (
        df["content_clean"].astype(str).str.strip()
    )

    df = df[
        df["category"] != ""
    ].copy()

    df["_normalized_title"] = (
        df["title_clean"].str.lower().str.strip()
    )

    df = df.drop_duplicates(
        subset=["_normalized_title"]
    ).copy()

    df["text"] = (
        df["title_clean"] + " " +
        df["content_clean"]
    ).str.strip()

    df = df[
        df["text"].str.len() > 0
    ].copy()

    df.reset_index(drop=True, inplace=True)

    print("Cleaned records:", len(df))

    print("\nCategory distribution:")
    print(df["category"].value_counts().sort_index())

    num_classes = df["category"].nunique()

    print("\nTotal classes:", num_classes)

    # --------------------------------------------------------
    # STEP 3: LABEL ENCODING
    # --------------------------------------------------------

    print("\n[3/9] Encoding labels...")

    label_encoder = LabelEncoder()

    labels = label_encoder.fit_transform(
        df["category"]
    )

    class_names = label_encoder.classes_

    print("Classes:", list(class_names))

    # --------------------------------------------------------
    # STEP 4: DATA SPLITTING
    # --------------------------------------------------------

    print("\n[4/9] Splitting dataset...")

    texts = df["text"].tolist()

    X_train, X_temp, y_train, y_temp = train_test_split(
        texts,
        labels,
        test_size=0.20,
        random_state=SEED,
        stratify=labels
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=SEED,
        stratify=y_temp
    )

    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))
    print("Testing records:", len(X_test))

    # --------------------------------------------------------
    # STEP 5: BUILD VOCABULARY
    # --------------------------------------------------------

    print("\n[5/9] Building vocabulary...")

    word_counter = Counter()

    for text in X_train:

        word_counter.update(
            tokenize(text)
        )

    most_common = word_counter.most_common(
        MAX_VOCAB_SIZE - 2
    )

    vocabulary = {
        "<PAD>": PAD_ID,
        "<UNK>": UNK_ID
    }

    for index, (word, count) in enumerate(
        most_common,
        start=2
    ):

        vocabulary[word] = index

    print("Vocabulary size:", len(vocabulary))

    # --------------------------------------------------------
    # STEP 6: PREPARE SEQUENCES
    # --------------------------------------------------------

    print("\n[6/9] Preparing numerical sequences...")

    train_inputs, train_lengths = prepare_sequences(
        X_train,
        vocabulary
    )

    val_inputs, val_lengths = prepare_sequences(
        X_val,
        vocabulary
    )

    test_inputs, test_lengths = prepare_sequences(
        X_test,
        vocabulary
    )

    train_labels = torch.tensor(
        y_train,
        dtype=torch.long
    )

    val_labels = torch.tensor(
        y_val,
        dtype=torch.long
    )

    test_labels = torch.tensor(
        y_test,
        dtype=torch.long
    )

    train_dataset = TensorDataset(
        train_inputs,
        train_lengths,
        train_labels
    )

    val_dataset = TensorDataset(
        val_inputs,
        val_lengths,
        val_labels
    )

    test_dataset = TensorDataset(
        test_inputs,
        test_lengths,
        test_labels
    )

    # --------------------------------------------------------
    # STEP 7: BALANCED SAMPLING
    # --------------------------------------------------------

    print("\n[7/9] Configuring balanced sampling...")

    class_counts = np.bincount(
        y_train,
        minlength=num_classes
    )

    class_weights = 1.0 / class_counts

    sample_weights = class_weights[y_train]

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(
            sample_weights,
            dtype=torch.double
        ),
        num_samples=len(train_dataset),
        replacement=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    print("\nOriginal training distribution:")

    distribution = []

    expected_samples = len(train_dataset) / num_classes

    for index, class_name in enumerate(class_names):

        print(
            f"{class_name}: {class_counts[index]:,}"
        )

        distribution.append({

            "Category": class_name,

            "Original_Training_Count": int(
                class_counts[index]
            ),

            "Expected_Samples_Per_Epoch": round(
                expected_samples
            )

        })

    pd.DataFrame(distribution).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "balanced_distribution.csv"
        ),
        index=False
    )

    print("\nBalanced sampling enabled.")

    print("Expected samples per class:", round(expected_samples))
    print("Samples per epoch:", len(train_dataset))
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Testing batches:", len(test_loader))

    # --------------------------------------------------------
    # STEP 8: BUILD MODEL
    # --------------------------------------------------------

    print("\n[8/9] Building fast LSTM model...")

    model = NewsLSTM(
        vocab_size=len(vocabulary),
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_classes=num_classes,
        dropout=DROPOUT
    ).to(DEVICE)

    print(model)

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print("\nTotal parameters:", f"{total_parameters:,}")

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=1
    )

    # --------------------------------------------------------
    # STEP 9: TRAINING
    # --------------------------------------------------------

    print("\n[9/9] Starting fast LSTM training...")

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_macro_f1": [],
        "learning_rate": []
    }

    best_macro_f1 = -1.0
    best_epoch = 0

    patience_counter = 0

    best_model_path = os.path.join(
        OUTPUT_DIR,
        "best_lstm_model.pth"
    )

    training_start = time.time()

    for epoch in range(1, EPOCHS + 1):

        print("\n" + "=" * 70)
        print(f"EPOCH [{epoch}/{EPOCHS}]")
        print("=" * 70)

        epoch_start = time.time()

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            epoch
        )

        val_results = evaluate_model(
            model,
            val_loader,
            criterion
        )

        scheduler.step(val_results["loss"])

        val_loss = val_results["loss"]
        val_accuracy = val_results["accuracy"]
        val_macro_f1 = val_results["macro_f1"]

        current_lr = optimizer.param_groups[0]["lr"]

        epoch_time = (
            time.time() - epoch_start
        ) / 60

        print("\nEpoch Results:")

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_accuracy:.4f}")

        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.4f}")
        print(f"Validation Macro F1: {val_macro_f1:.4f}")

        print(f"Learning Rate: {current_lr:.6f}")
        print(f"Epoch Time: {epoch_time:.2f} minutes")

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)

        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        history["val_macro_f1"].append(val_macro_f1)

        history["learning_rate"].append(current_lr)

        # Best model selection using validation Macro F1
        if val_macro_f1 > best_macro_f1:

            best_macro_f1 = val_macro_f1
            best_epoch = epoch

            patience_counter = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_macro_f1": best_macro_f1
                },
                best_model_path
            )

            print("\nBest model saved!")

        else:

            patience_counter += 1

            print(
                f"\nNo improvement: "
                f"{patience_counter}/{EARLY_STOPPING_PATIENCE}"
            )

        pd.DataFrame(history).to_csv(
            os.path.join(
                OUTPUT_DIR,
                "training_history.csv"
            ),
            index=False
        )

        if patience_counter >= EARLY_STOPPING_PATIENCE:

            print("\nEarly stopping activated.")
            break

    total_training_time = (
        time.time() - training_start
    ) / 60

    print("\nTraining completed!")

    print(
        f"Total training time: "
        f"{total_training_time:.2f} minutes"
    )

    print("Best epoch:", best_epoch)
    print("Best validation Macro F1:", round(best_macro_f1, 4))

    # --------------------------------------------------------
    # LOAD BEST MODEL
    # --------------------------------------------------------

    print("\nLoading best LSTM model...")

    checkpoint = torch.load(
        best_model_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # --------------------------------------------------------
    # FINAL TEST EVALUATION
    # --------------------------------------------------------

    print("\nEvaluating best LSTM model...")

    test_results, true_labels, predictions = evaluate_model(
        model,
        test_loader,
        criterion,
        return_predictions=True
    )

    test_loss = test_results["loss"]

    test_accuracy = accuracy_score(
        true_labels,
        predictions
    )

    macro_precision = precision_score(
        true_labels,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        true_labels,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        true_labels,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        true_labels,
        predictions,
        average="weighted",
        zero_division=0
    )

    print("\n" + "=" * 75)
    print("FINAL FAST LSTM TEST RESULTS")
    print("=" * 75)

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Accuracy: {test_accuracy:.4f}")
    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall: {macro_recall:.4f}")
    print(f"Macro F1 Score: {macro_f1:.4f}")
    print(f"Weighted F1 Score: {weighted_f1:.4f}")

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    report = classification_report(
        true_labels,
        predictions,
        target_names=class_names,
        zero_division=0
    )

    print("\nClassification Report:\n")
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

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        true_labels,
        predictions
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        values_format="d"
    )

    plt.title("Fast LSTM - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "confusion_matrix.png"
        ),
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # LOSS CURVE
    # --------------------------------------------------------

    plt.figure(figsize=(9, 5))

    plt.plot(
        history["train_loss"],
        label="Training Loss"
    )

    plt.plot(
        history["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Fast LSTM - Loss Curve")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "loss_curve.png"
        ),
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # ACCURACY CURVE
    # --------------------------------------------------------

    plt.figure(figsize=(9, 5))

    plt.plot(
        history["train_accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Fast LSTM - Accuracy Curve")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "accuracy_curve.png"
        ),
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # TEST PREDICTIONS
    # --------------------------------------------------------

    prediction_df = pd.DataFrame({

        "Actual_Category": label_encoder.inverse_transform(
            true_labels
        ),

        "Predicted_Category": label_encoder.inverse_transform(
            predictions
        ),

        "Correct": true_labels == predictions

    })

    prediction_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "test_predictions.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # SAVE VOCABULARY
    # --------------------------------------------------------

    with open(
        os.path.join(
            OUTPUT_DIR,
            "vocabulary.pkl"
        ),
        "wb"
    ) as file:

        pickle.dump(vocabulary, file)

    # --------------------------------------------------------
    # SAVE LABEL MAPPING
    # --------------------------------------------------------

    label_mapping = {
        str(index): str(label)
        for index, label in enumerate(class_names)
    }

    with open(
        os.path.join(
            OUTPUT_DIR,
            "label_mapping.json"
        ),
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            label_mapping,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # SAVE MODEL CONFIGURATION
    # --------------------------------------------------------

    model_config = {

        "model": "Unidirectional LSTM",

        "vocabulary_size": len(vocabulary),

        "maximum_sequence_length": MAX_LENGTH,

        "embedding_dimension": EMBEDDING_DIM,

        "hidden_dimension": HIDDEN_DIM,

        "bidirectional": False,

        "dropout": DROPOUT,

        "batch_size": BATCH_SIZE,

        "maximum_epochs": EPOCHS,

        "best_epoch": best_epoch,

        "early_stopping_patience": EARLY_STOPPING_PATIENCE,

        "learning_rate": LEARNING_RATE,

        "optimizer": "Adam",

        "sampling": "WeightedRandomSampler",

        "device": str(DEVICE),

        "classes": list(class_names)

    }

    with open(
        os.path.join(
            OUTPUT_DIR,
            "model_config.json"
        ),
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            model_config,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # SAVE FINAL METRICS
    # --------------------------------------------------------

    final_metrics = {

        "model": "Fast Optimized LSTM",

        "best_epoch": best_epoch,

        "best_validation_macro_f1": float(best_macro_f1),

        "test_loss": float(test_loss),

        "accuracy": float(test_accuracy),

        "macro_precision": float(macro_precision),

        "macro_recall": float(macro_recall),

        "macro_f1": float(macro_f1),

        "weighted_f1": float(weighted_f1),

        "training_time_minutes": float(total_training_time),

        "training_records": len(X_train),

        "validation_records": len(X_val),

        "testing_records": len(X_test)

    }

    with open(
        os.path.join(
            OUTPUT_DIR,
            "final_metrics.json"
        ),
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_metrics,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("FAST OPTIMIZED LSTM COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print("\nResults saved at:")
    print(OUTPUT_DIR)

    print("\nGenerated files:")

    files = [
        "accuracy_curve.png",
        "balanced_distribution.csv",
        "best_lstm_model.pth",
        "classification_report.txt",
        "confusion_matrix.png",
        "final_metrics.json",
        "label_mapping.json",
        "loss_curve.png",
        "model_config.json",
        "test_predictions.csv",
        "training_history.csv",
        "vocabulary.pkl"
    ]

    for filename in files:

        print("-", filename)

    print("\nFast LSTM experiment finished!")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()
