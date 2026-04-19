from pathlib import Path
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import cv2

# -------------------------
# Config
# -------------------------
IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "best_tb_model.pth"
IMAGE_PATH = "split_dataset/test/TB/shen_shenzhen_tb (29).png"

# -------------------------
# Load model
# -------------------------
model = models.densenet121(weights=None)
num_features = model.classifier.in_features
model.classifier = torch.nn.Linear(num_features, 2)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()


for module in model.modules():
    if hasattr(module, "inplace"):
        module.inplace = False

# -------------------------
# Transform (FIXED)
# -------------------------
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -------------------------
# Load image
# -------------------------
img = Image.open(IMAGE_PATH).convert("RGB")
input_tensor = transform(img).unsqueeze(0).to(DEVICE)

# -------------------------
# Hooks
# -------------------------
features = []
gradients = []

def forward_hook(module, input, output):
    features.clear()
    features.append(output.clone())   

def backward_hook(module, grad_input, grad_output):
    gradients.clear()
    gradients.append(grad_output[0].clone())  


target_layer = model.features.norm5

forward_handle = target_layer.register_forward_hook(forward_hook)
backward_handle = target_layer.register_backward_hook(backward_hook)

# -------------------------
# Forward
# -------------------------
output = model(input_tensor)
probs = F.softmax(output, dim=1)

tb_prob = probs[0][1].item()
print(f"TB Probability: {tb_prob:.4f}")


target_class = 1

model.zero_grad()
output[:, target_class].backward()

# -------------------------
# Grad-CAM
# -------------------------
grads = gradients[0]
acts = features[0]

weights = grads.mean(dim=(2, 3), keepdim=True)
cam = (weights * acts).sum(dim=1).squeeze()
cam = F.relu(cam)

cam = cam.detach().cpu().numpy()


cam = cv2.GaussianBlur(cam, (15, 15), 0)

# normalize
cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

# resize
cam = cv2.resize(cam, (IMAGE_SIZE, IMAGE_SIZE))

# -------------------------
# Prepare original image
# -------------------------
img_np = np.array(img.resize((IMAGE_SIZE, IMAGE_SIZE))) / 255.0

heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0


overlay = 0.7 * img_np + 0.3 * heatmap
overlay = np.clip(overlay, 0, 1)

# -------------------------
# Save figures
# -------------------------
plt.figure(figsize=(6, 6))
plt.imshow(img_np)
plt.title("Original Image")
plt.axis("off")
plt.savefig("gradcam_original.png")
plt.close()

plt.figure(figsize=(6, 6))
plt.imshow(cam, cmap="jet")
plt.title("Grad-CAM Heatmap")
plt.axis("off")
plt.savefig("gradcam_heatmap.png")
plt.close()

plt.figure(figsize=(6, 6))
plt.imshow(overlay)
plt.title("Grad-CAM Overlay")
plt.axis("off")
plt.savefig("gradcam_overlay.png")
plt.close()

print("Saved:")
print("gradcam_original.png")
print("gradcam_heatmap.png")
print("gradcam_overlay.png")

forward_handle.remove()
backward_handle.remove()