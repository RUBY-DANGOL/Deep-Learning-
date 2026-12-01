"""Interactive explorer for the trained LeNet-5 MNIST classifier."""
from pathlib import Path
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="LeNet Lab", page_icon="🔢", layout="wide")


class LeNet5(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 6, 5)
        self.s2 = nn.AvgPool2d(2, 2)
        self.c3 = nn.Conv2d(6, 16, 5)
        self.s4 = nn.AvgPool2d(2, 2)
        self.c5 = nn.Conv2d(16, 120, 5)
        self.f6 = nn.Linear(120, 84)
        self.output = nn.Linear(84, 10)
        self.activation = nn.Tanh()

    def forward(self, x):
        x = self.s2(self.activation(self.c1(x)))
        x = self.s4(self.activation(self.c3(x)))
        x = self.activation(self.c5(x))
        return self.output(self.activation(self.f6(torch.flatten(x, 1))))


@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(ROOT / "lenet5_mnist_weights.pth", map_location=device, weights_only=True)
    model = LeNet5().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint, device


@st.cache_resource
def test_data():
    return datasets.MNIST(root=str(ROOT / "data"), train=False, download=False,
                          transform=transforms.Compose([transforms.Pad(2), transforms.ToTensor()]))


@st.cache_data
def training_history():
    notebook = json.loads((ROOT / "LeNet5_MNIST_Training_Presentation.ipynb").read_text(encoding="utf-8"))
    text = "".join("".join(o.get("text", [])) for c in notebook["cells"] for o in c.get("outputs", []))
    rows = re.findall(r"Epoch\s+(\d+)/\d+ \| Train loss ([\d.]+) \| Train acc ([\d.]+)% \| Val loss ([\d.]+) \| Val acc ([\d.]+)%", text)
    return np.array([[float(v) for v in row] for row in rows])


@st.cache_data(show_spinner="Evaluating the 10,000 held-out test images…")
def evaluate(_model, _device):
    truth, predicted = [], []
    loss_sum = 0.0
    with torch.inference_mode():
        for images, labels in DataLoader(test_data(), batch_size=256):
            logits = _model(images.to(_device))
            loss_sum += nn.functional.cross_entropy(logits, labels.to(_device), reduction="sum").item()
            truth.extend(labels.tolist())
            predicted.extend(logits.argmax(1).cpu().tolist())
    return (np.mean(np.array(truth) == np.array(predicted)), loss_sum / len(truth),
            confusion_matrix(truth, predicted, labels=list(range(10))),
            classification_report(truth, predicted, labels=list(range(10)), output_dict=True, zero_division=0))


def uploaded_tensor(file, invert):
    image = Image.open(file).convert("L")
    if invert:
        image = ImageOps.invert(image)
    image = ImageOps.contain(image, (28, 28), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(image, ((28 - image.width) // 2, (28 - image.height) // 2))
    return transforms.ToTensor()(ImageOps.expand(canvas, border=2, fill=0))


model, checkpoint, device = load_model()
st.title("🔢 LeNet Lab")
st.caption("Explore a real MNIST classifier: make a prediction, inspect its training, and look inside its layers.")
st.sidebar.header("Model status")
st.sidebar.success(f"Running on {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
st.sidebar.write(f"Selected checkpoint: epoch **{checkpoint['selected_epoch']}**")
st.sidebar.write("61,706 trainable parameters · PyTorch")

predict_tab, analytics_tab, explain_tab = st.tabs(["Try the model", "Training & analytics", "How it works"])

with predict_tab:
    st.subheader("Classify a handwritten digit")
    source = st.radio("Choose an input", ["MNIST test image", "Upload an image"], horizontal=True)
    truth = None
    if source == "MNIST test image":
        index = st.number_input("Test image index", min_value=0, max_value=9999, value=0, step=1)
        image, truth = test_data()[index]
    else:
        file = st.file_uploader("Upload a single digit image", type=["png", "jpg", "jpeg", "bmp"])
        invert = st.checkbox("Invert colors (dark digit on light background)", value=True)
        if file is None:
            st.info("Upload an image to run inference. Until then, a sample test image is shown.")
            image, truth = test_data()[0]
        else:
            image = uploaded_tensor(file, invert)
        st.caption("The image is resized to fit 28×28, then padded to 32×32. Uploaded handwriting can differ from MNIST.")
    with torch.inference_mode():
        probabilities = model(image.unsqueeze(0).to(device)).softmax(1)[0].cpu().numpy()
    prediction = int(probabilities.argmax())
    left, right = st.columns([1, 2])
    with left:
        st.image((image.squeeze().numpy() * 255).astype(np.uint8), caption="Model input · 32 × 32", width="stretch", clamp=True)
        st.metric("Prediction", str(prediction), f"{probabilities[prediction]:.1%} model score")
        if truth is not None:
            st.write(f"Actual label: **{truth}** · {'Correct' if prediction == truth else 'Incorrect'}")
    with right:
        st.write("Scores for each digit")
        st.bar_chart({"Score": probabilities}, x_label="Digit", y_label="Softmax score")
        st.caption("Scores sum to 100%; they are not guarantees of correctness.")

with analytics_tab:
    history = training_history()
    st.subheader("Training history")
    st.caption("Five epochs, seed 42, Adam at 0.001, batch size 128. The checkpoint with the lowest validation loss was selected.")
    if len(history):
        data = pd.DataFrame(history, columns=["Epoch", "Train loss", "Train accuracy", "Validation loss", "Validation accuracy"]).set_index("Epoch")
        a, b = st.columns(2)
        with a:
            st.write("Cross-entropy loss")
            st.line_chart(data[["Train loss", "Validation loss"]])
        with b:
            st.write("Accuracy (%)")
            st.line_chart(data[["Train accuracy", "Validation accuracy"]])
        st.dataframe(data, use_container_width=True)
    else:
        st.warning("Training output was not found in the notebook. The checkpoint still contains history through the selected epoch.")
    st.divider()
    st.subheader("Held-out test evaluation")
    st.caption("The official 10,000-image test set is separate from training and validation.")
    if st.button("Compute test analytics"):
        acc, loss, cm, report = evaluate(model, device)
        a, b, c = st.columns(3)
        a.metric("Test accuracy", f"{acc:.2%}")
        b.metric("Test loss", f"{loss:.4f}")
        c.metric("Test images", f"{cm.sum():,}")
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, cmap="Blues")
        ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit", ylabel="Actual digit", title="Confusion matrix")
        for i in range(10):
            for j in range(10):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7, color="white" if cm[i, j] > cm.max()/2 else "black")
        fig.colorbar(im, ax=ax)
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(pd.DataFrame(report).T.loc[[str(i) for i in range(10)], ["precision", "recall", "f1-score", "support"]], use_container_width=True)

with explain_tab:
    st.subheader("From pixels to a prediction")
    st.markdown("**32×32 image → convolution → average pooling → convolution → average pooling → convolution → dense layers → 10 scores**")
    st.write("Convolution filters learn local patterns such as edges and curves. Pooling reduces spatial size. Later layers combine these features into digit scores. The final softmax converts the scores into proportions for display.")
    st.caption("This is a teaching adaptation of LeNet-5: full C3 connections, fixed average pooling, tanh activations, and a cross-entropy classifier.")
    st.subheader("Activations for the selected input")
    with torch.inference_mode():
        x = image.unsqueeze(0).to(device)
        c1 = model.activation(model.c1(x))
        c3 = model.activation(model.c3(model.s2(c1)))
    fig, axes = plt.subplots(2, 8, figsize=(14, 4))
    for i in range(8):
        if i < 6:
            axes[0, i].imshow(c1[0, i].cpu(), cmap="viridis")
            axes[0, i].set_title(f"C1 · {i+1}")
        axes[1, i].imshow(c3[0, i].cpu(), cmap="viridis")
        axes[1, i].set_title(f"C3 · {i+1}")
        axes[0, i].axis("off")
        axes[1, i].axis("off")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("The first row shows all six first-layer maps; the second shows eight of the sixteen next-layer maps. Colors show activation strength, not a digit label.")
