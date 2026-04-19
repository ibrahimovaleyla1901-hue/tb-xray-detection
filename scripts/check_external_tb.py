from torchvision import models, transforms
import torch
from PIL import Image
import os
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "best_tb_model.pth"
DATASET_PATH = "external_test"

# -------------------------
# MODEL
# -------------------------
model = models.densenet121(weights=None)
model.classifier = torch.nn.Linear(model.classifier.in_features, 2)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

# -------------------------
# TRANSFORM (IMPORTANT)
# -------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -------------------------
# TEST LOOP
# -------------------------
y_true = []
y_pred = []

for label_name in ["TB", "NON_TB"]:
    folder = os.path.join(DATASET_PATH, label_name)

    for img_name in os.listdir(folder):
        path = os.path.join(folder, img_name)

        image = Image.open(path).convert("RGB")
        x = transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            out = model(x)
            probs = torch.softmax(out, dim=1)

        tb_prob = probs[0][1].item()

        pred = 1 if tb_prob > 0.4 else 0

        true = 1 if label_name == "TB" else 0

        y_true.append(true)
        y_pred.append(pred)

# -------------------------
# RESULTS
# -------------------------
report = classification_report(y_true, y_pred, target_names=["NON_TB", "TB"])
cm = confusion_matrix(y_true, y_pred)

print("\nClassification Report:")
print(report)

print("\nConfusion Matrix:")
print(cm)

# -------------------------
# SAVE TO FILE
# -------------------------
with open("external_results.txt", "w", encoding="utf-8") as f:
    f.write("EXTERNAL TEST RESULTS\n")
    f.write("="*40 + "\n\n")
    
    f.write("Classification Report:\n")
    f.write(report)
    
    f.write("\n\nConfusion Matrix:\n")
    f.write(str(cm))

print("\nSaved to external_results.txt")