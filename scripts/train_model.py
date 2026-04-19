import pandas as pd
from pathlib import Path
import copy
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_curve, auc, classification_report, confusion_matrix
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import pandas as pd
import json

# -------------------------
# Paths
# -------------------------
BASE = Path(".")
DATA_DIR = BASE / "split_dataset"

# -------------------------
# Config
# -------------------------
BATCH_SIZE = 16
IMAGE_SIZE = 224
EPOCHS = 20
LEARNING_RATE = 5e-5
THRESHOLD = 0.3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", DEVICE)

# -------------------------
# Transforms
# -------------------------
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.RandomApply([
        transforms.ColorJitter(brightness=0.3, contrast=0.3)
    ], p=0.5),
    transforms.ToTensor(),
])

val_test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])

# -------------------------
# Datasets
# -------------------------
train_dataset = datasets.ImageFolder(DATA_DIR / "train", transform=train_transform)
val_dataset = datasets.ImageFolder(DATA_DIR / "val", transform=val_test_transform)
test_dataset = datasets.ImageFolder(DATA_DIR / "test", transform=val_test_transform)

print("Classes:", train_dataset.classes)
assert train_dataset.classes == ["NON_TB", "TB"], f"Unexpected class order: {train_dataset.classes}"

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# -------------------------
# Model
# -------------------------
model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)

for param in model.parameters():
    param.requires_grad = False

for param in model.features.denseblock3.parameters():
    param.requires_grad = True

for param in model.features.denseblock4.parameters():
    param.requires_grad = True

for param in model.features.norm5.parameters():
    param.requires_grad = True

num_features = model.classifier.in_features
model.classifier = nn.Linear(num_features, 2)

model = model.to(DEVICE)

# -------------------------
# Loss and optimizer
# -------------------------
class_weights = torch.tensor([1.0, 2.0], dtype=torch.float32).to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE
)

# -------------------------
# Train loop setup
# -------------------------
best_val_loss = float("inf")
best_model_wts = copy.deepcopy(model.state_dict())

train_losses = []
val_losses = []
train_accs = []
val_accs = []

# -------------------------
# Training
# -------------------------
for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    # ---- Train ----
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        _, preds = torch.max(outputs, 1)

        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data).item()
        total += labels.size(0)

    train_loss = running_loss / total
    train_acc = running_corrects / total

    train_losses.append(train_loss)
    train_accs.append(train_acc)

    # ---- Validation ----
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            _, preds = torch.max(outputs, 1)

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data).item()
            total += labels.size(0)

    val_loss = running_loss / total
    val_acc = running_corrects / total

    val_losses.append(val_loss)
    val_accs.append(val_acc)

    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
    print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}")

    # ---- Save best model ----
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_wts = copy.deepcopy(model.state_dict())
        torch.save(model.state_dict(), "best_tb_model.pth")
        print("Best model updated and saved.")

# -------------------------
# Load best model
# -------------------------
model.load_state_dict(best_model_wts)
print("\nBest model loaded from memory.")

# -------------------------
# Save training curves
# -------------------------
plt.figure(figsize=(8, 5))
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Validation Loss")
plt.legend()
plt.title("Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.savefig("loss_curve.png")
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(train_accs, label="Train Accuracy")
plt.plot(val_accs, label="Validation Accuracy")
plt.legend()
plt.title("Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.savefig("accuracy_curve.png")
plt.close()

print("Loss and accuracy curves updated.")

# -------------------------
# Test evaluation
# -------------------------
print("\nTEST STARTED")

model.eval()
all_labels = []
all_preds = []
all_tb_probs = []

with torch.no_grad():
    for i, (inputs, labels) in enumerate(test_loader):
        print(f"Processing batch {i + 1}/{len(test_loader)}")

        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(inputs)
        probs = F.softmax(outputs, dim=1)

        tb_probs = probs[:, 1]
        preds = (tb_probs > THRESHOLD).long()

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_tb_probs.extend(tb_probs.cpu().numpy())

print("TEST FINISHED")

# -------------------------
# Metrics
# -------------------------
report_text = classification_report(
    all_labels,
    all_preds,
    target_names=train_dataset.classes
)

cm = confusion_matrix(all_labels, all_preds)

print("\nClassification Report:")
print(report_text)

print("\nConfusion Matrix:")
print(cm)

# -------------------------
# ROC + AUC
# -------------------------
fpr, tpr, _ = roc_curve(all_labels, all_tb_probs)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig("roc_curve.png")
plt.close()

print(f"\nROC-AUC: {roc_auc:.4f}")
print("ROC curve updated.")

# -------------------------
# Save results to TXT
# -------------------------
with open("results.txt", "w", encoding="utf-8") as f:
    f.write("Classification Report:\n")
    f.write(report_text)
    f.write("\n\nConfusion Matrix:\n")
    f.write(str(cm))
    f.write(f"\n\nROC-AUC: {roc_auc:.4f}")

print("Results saved to results.txt")

# -------------------------
# Save results to CSV
# -------------------------
report_dict = classification_report(
    all_labels,
    all_preds,
    target_names=train_dataset.classes,
    output_dict=True
)

df_report = pd.DataFrame(report_dict).transpose()
df_report.to_csv("classification_report.csv", index=True)

df_cm = pd.DataFrame(
    cm,
    index=["Actual_NON_TB", "Actual_TB"],
    columns=["Pred_NON_TB", "Pred_TB"]
)
df_cm.to_csv("confusion_matrix.csv", index=True)

print("CSV files saved: classification_report.csv, confusion_matrix.csv")

# -------------------------
# Save results to JSON
# -------------------------
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(report_dict, f, indent=4)

print("JSON file saved: results.json")
print("\nAll done.")