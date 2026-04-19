from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import models, transforms
import gradio as gr
import numpy as np
import cv2

# -------------------------
# CONFIG
# -------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224
THRESHOLD = 0.4
MODEL_PATH = "best_tb_model.pth"

# -------------------------
# LOAD MODEL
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
# TRANSFORM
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
# GRAD-CAM FUNCTION
# -------------------------
def generate_gradcam(image, model):
    features = []
    gradients = []

    def forward_hook(module, input, output):
        features.clear()
        features.append(output.clone())

    def backward_hook(module, grad_input, grad_output):
        gradients.clear()
        gradients.append(grad_output[0].clone())

    target_layer = model.features.norm5

    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_backward_hook(backward_hook)

    img_tensor = transform(image).unsqueeze(0).to(DEVICE)

    output = model(img_tensor)
    model.zero_grad()

    # TB class
    output[:, 1].backward()

    grads = gradients[0]
    acts = features[0]

    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = (weights * acts).sum(dim=1).squeeze()
    cam = torch.relu(cam)

    cam = cam.cpu().detach().numpy()
    cam = cv2.GaussianBlur(cam, (15, 15), 0)

    cam = (cam - cam.min()) / (cam.max() + 1e-8)

    cam = cv2.resize(cam, (image.size[0], image.size[1]))

    heatmap = np.uint8(255 * cam)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    img_np = np.array(image)

    overlay = 0.7 * img_np + 0.3 * heatmap
    overlay = overlay.astype(np.uint8)

    fh.remove()
    bh.remove()

    return overlay

# -------------------------
# PREDICT FUNCTION
# -------------------------
def predict(image: Image.Image):
    image = image.convert("RGB")

    x = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(x)
        probs = F.softmax(outputs, dim=1)[0]

    non_tb_prob = float(probs[0].cpu())
    tb_prob = float(probs[1].cpu())

    pred = "TB" if tb_prob > THRESHOLD else "NON_TB"

    # Grad-CAM
    gradcam_img = generate_gradcam(image, model)

    return (
        {
            "TB": tb_prob,
            "NON_TB": non_tb_prob,
        },
        f"Prediction: {pred}",
        gradcam_img
    )

# -------------------------
# GRADIO UI
# -------------------------
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Chest X-ray"),
    outputs=[
        gr.Label(label="Probabilities"),
        gr.Textbox(label="Prediction"),
        gr.Image(label="Grad-CAM Visualization")
    ],
    title="🫁 Tuberculosis Detection + Explainable AI",
    description="Upload a chest X-ray image. Model predicts TB / Non-TB and shows where it is looking using Grad-CAM."
)

# -------------------------
# RUN
# -------------------------
if __name__ == "__main__":
    demo.launch(share=True)