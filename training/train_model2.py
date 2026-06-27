import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
import joblib
import os
import json

print("=" * 50)
print("MODEL 2 - SMS TEXT CLASSIFIER (MuRIL)")
print("=" * 50)

# Check if GPU available
# On Windows CPU training will be slower but works
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nUsing device: {device}")
if device.type == 'cpu':
    print("No GPU found. Training on CPU.")
    print("This will take 15-20 minutes. That is normal.")

# ─────────────────────────────────────────
# STEP 1: LOAD AND PREPARE DATA
# ─────────────────────────────────────────

print("\nLoading SMS dataset...")
df = pd.read_csv("data/raw/fraud_sms.csv")
print(f"Total SMS: {len(df)}")
print(f"Fraud: {len(df[df['label']==1])}")
print(f"Legitimate: {len(df[df['label']==0])}")

# We are doing two things with this model:
# Task A: Binary classification (fraud vs safe)
# Task B: Category classification (which type of fraud)
# We train for Task A first as it is more important

# Use binary labels for now
# 1 = fraud, 0 = safe
df_binary = df[['sms_text', 'label']].copy()
df_binary = df_binary.dropna()
df_binary['sms_text'] = df_binary['sms_text'].astype(str)

print(f"\nAfter cleaning: {len(df_binary)} samples")

# ─────────────────────────────────────────
# STEP 2: TRAIN TEST SPLIT
# ─────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    df_binary['sms_text'].values,
    df_binary['label'].values,
    test_size=0.2,
    random_state=42,
    stratify=df_binary['label'].values
)

print(f"\nTraining set: {len(X_train)} SMS")
print(f"Test set: {len(X_test)} SMS")

# ─────────────────────────────────────────
# STEP 3: LOAD MURIL TOKENIZER
# ─────────────────────────────────────────

print("\nLoading MuRIL tokenizer...")
print("First time: downloads ~900MB model. Please wait...")

MODEL_NAME = "google/muril-base-cased"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print("Tokenizer loaded.")

# Show what tokenization looks like
sample_sms = "Dear SBI customer your KYC expires today sbi-kyc.xyz"
tokens = tokenizer.tokenize(sample_sms)
print(f"\nExample tokenization:")
print(f"  Input:  '{sample_sms}'")
print(f"  Tokens: {tokens}")

# ─────────────────────────────────────────
# STEP 4: CREATE PYTORCH DATASET
# ─────────────────────────────────────────

class SMSDataset(Dataset):
    """
    PyTorch Dataset for SMS classification.
    Converts raw SMS text to tokenized tensors
    that MuRIL can process.
    """
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])

        # Tokenize the SMS text
        # padding=True: pad short SMS to same length
        # truncation=True: cut SMS longer than max_length
        # max_length=128: SMS are short, 128 tokens enough
        encoding = self.tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

# Create datasets
print("\nCreating datasets...")
train_dataset = SMSDataset(X_train, y_train, tokenizer)
test_dataset = SMSDataset(X_test, y_test, tokenizer)
print(f"Train dataset: {len(train_dataset)} samples")
print(f"Test dataset: {len(test_dataset)} samples")

# ─────────────────────────────────────────
# STEP 5: LOAD MURIL MODEL
# ─────────────────────────────────────────

print("\nLoading MuRIL model for classification...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2  # binary: fraud or safe
)
model = model.to(device)
# Freeze all MuRIL base layers
for param in model.bert.parameters():
    param.requires_grad = False

# Unfreeze only last 2 encoder layers
for param in model.bert.encoder.layer[-2:].parameters():
    param.requires_grad = True

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters after freezing: {trainable:,}")
print("Model loaded.")

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

# ─────────────────────────────────────────
# STEP 6: TRAINING ARGUMENTS
# ─────────────────────────────────────────

# Calculate class weights to handle imbalance
# We have 1356 fraud and 179 legitimate
# Without weights model ignores legitimate SMS
fraud_count = len(df_binary[df_binary['label']==1])
safe_count = len(df_binary[df_binary['label']==0])
total = len(df_binary)

weight_fraud = total / (2 * fraud_count)
weight_safe = total / (2 * safe_count)

print(f"\nClass weights:")
print(f"  Fraud weight: {weight_fraud:.3f}")
print(f"  Safe weight:  {weight_safe:.3f}")

os.makedirs("models/model2_sms", exist_ok=True)

training_args = TrainingArguments(
    output_dir="models/model2_sms",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    warmup_steps=50,
    weight_decay=0.01,
    logging_dir="models/model2_sms/logs",
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    fp16=False,  # set True if you have GPU
    dataloader_num_workers=0,  # 0 for Windows
    report_to="none"  # disable wandb
)

# ─────────────────────────────────────────
# STEP 7: CUSTOM TRAINER WITH CLASS WEIGHTS
# ─────────────────────────────────────────

class WeightedTrainer(Trainer):
    """
    Custom trainer that applies class weights
    to handle imbalanced dataset.
    Penalises mistakes on legitimate SMS more heavily
    since they are underrepresented.
    """
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        # Apply class weights
        weights = torch.tensor(
            [weight_safe, weight_fraud],
            dtype=torch.float
        ).to(device)

        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
        loss = loss_fn(logits, labels)

        return (loss, outputs) if return_outputs else loss

# ─────────────────────────────────────────
# STEP 8: TRAIN
# ─────────────────────────────────────────

print("\nStarting training...")
print("Epoch 1/3, 2/3, 3/3 will print below")
print("On CPU this takes 15-20 minutes. Normal.")
print("-" * 40)

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

trainer.train()
print("-" * 40)
print("Training complete.")

# ─────────────────────────────────────────
# STEP 9: EVALUATE
# ─────────────────────────────────────────

print("\nEvaluating on test set...")

model.eval()
all_preds = []
all_labels = []

test_loader = DataLoader(test_dataset, batch_size=16)

with torch.no_grad():
    for batch in test_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels']

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        preds = torch.argmax(outputs.logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

accuracy = accuracy_score(all_labels, all_preds)
print(f"\nACCURACY: {accuracy * 100:.2f}%")
print("\nDETAILED REPORT:")
print(classification_report(
    all_labels, all_preds,
    target_names=['Legitimate', 'Fraud']
))

# ─────────────────────────────────────────
# STEP 10: SAVE MODEL AND TOKENIZER
# ─────────────────────────────────────────

print("\nSaving model and tokenizer...")
model.save_pretrained("models/model2_sms/final")
tokenizer.save_pretrained("models/model2_sms/final")

# Save label mapping
label_map = {0: "legitimate", 1: "fraud"}
with open("models/model2_sms/label_map.json", "w") as f:
    json.dump(label_map, f)

print("Model saved to models/model2_sms/final/")
print("Tokenizer saved to models/model2_sms/final/")

print("\n" + "=" * 50)
print("MODEL 2 TRAINING COMPLETE")
print(f"Final Accuracy: {accuracy * 100:.2f}%")
print("=" * 50)
