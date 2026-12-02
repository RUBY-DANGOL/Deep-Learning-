"""Compare the three CIFAR-10 checkpoints from the presentation notebook."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import tkinter as tk
from tkinter import filedialog, ttk

from PIL import Image, ImageOps, ImageTk
import torch
from torch import nn
from torchvision import datasets, models, transforms


ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "checkpoints_presentation"
CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
VARIANTS = (
    ("scratch", "From scratch", "Random initialization", "#a596ff"),
    ("frozen", "Frozen backbone", "Only the classifier trained", "#64d0ef"),
    ("finetune", "Fine-tuned", "All pretrained layers updated", "#5ee3b2"),
)
BG = "#101620"
PANEL = "#1a2332"
TEXT = "#f4f7fc"
MUTED = "#b2c0d3"
TRACK = "#303e53"


class Predictor:
    def __init__(self):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        weights = models.ResNet18_Weights.DEFAULT.transforms()
        self.transform = transforms.Compose([
            transforms.Resize((96, 96)),
            transforms.ToTensor(),
            transforms.Normalize(weights.mean, weights.std),
        ])
        self.models = {}
        for key, *_ in VARIANTS:
            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
            path = CHECKPOINT_DIR / f"resnet18_{key}.pth"
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            self.models[key] = model.eval()

    @torch.inference_mode()
    def predict(self, image):
        batch = self.transform(image).unsqueeze(0)
        predictions = {}
        for key, model in self.models.items():
            probabilities, indices = model(batch).softmax(dim=1)[0].topk(3)
            predictions[key] = [
                (CLASSES[index], probability)
                for index, probability in zip(indices.tolist(), probabilities.tolist())
            ]
        return predictions


def label(parent, text, size=11, *, fg=TEXT, bg=PANEL, bold=False, **kwargs):
    return tk.Label(
        parent, text=text, fg=fg, bg=bg,
        font=("Segoe UI", size, "bold" if bold else "normal"), **kwargs,
    )


class ModelCard:
    def __init__(self, parent, title, description, color):
        self.color = color
        self.frame = tk.Frame(parent, bg=PANEL)
        label(self.frame, title, 14, bold=True).pack(anchor="w", padx=16, pady=(15, 0))
        label(self.frame, description, 10, fg=MUTED).pack(anchor="w", padx=16)
        self.prediction = label(self.frame, "—", 21, fg=color, bold=True)
        self.prediction.pack(anchor="w", padx=16, pady=(20, 0))
        self.match = label(self.frame, "", 10, fg=MUTED)
        self.match.pack(anchor="w", padx=16, pady=(0, 14))
        self.rows = []
        for _ in range(3):
            row = tk.Frame(self.frame, bg=PANEL)
            row.pack(fill="x", padx=16, pady=(0, 10))
            name = label(row, "", 10)
            name.pack(side="left")
            percent = label(row, "", 10, fg=MUTED)
            percent.pack(side="right")
            bar = tk.Frame(self.frame, bg=TRACK, height=4)
            bar.pack(fill="x", padx=16, pady=(0, 8))
            fill = tk.Frame(bar, bg=color)
            self.rows.append((name, percent, fill))

    def show(self, predictions, truth):
        top_class = predictions[0][0]
        self.prediction.config(text=top_class.title())
        match = "True label unavailable" if truth is None else (
            "Correct prediction" if top_class == truth else "Incorrect prediction"
        )
        self.match.config(text=match)
        for (name, percent, fill), (class_name, probability) in zip(self.rows, predictions):
            name.config(text=class_name.title())
            percent.config(text=f"{probability:.1%}")
            fill.place(relwidth=probability, relheight=1)

    def clear(self):
        self.prediction.config(text="—")
        self.match.config(text="")
        for name, percent, fill in self.rows:
            name.config(text="")
            percent.config(text="")
            fill.place_forget()


class ModelTester:
    def __init__(self, window):
        self.window = window
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.predictor = None
        self.dataset = None
        self.sample_index = None
        self.truth = None
        self.preview_image = None
        self.window.title("CIFAR-10 Model Tester")
        self.window.geometry("1080x645")
        self.window.minsize(980, 590)
        self.window.configure(bg=BG)
        self.window.protocol("WM_DELETE_WINDOW", self.close)

        style = ttk.Style(window)
        style.configure("TButton", padding=(10, 7))
        header = tk.Frame(window, bg=BG)
        header.pack(fill="x", padx=24, pady=(18, 14))
        label(header, "CIFAR-10 Model Tester", 25, bg=BG, bold=True).pack(anchor="w")
        label(header, "Compare three trained ResNet-18 models on the same image.",
              bg=BG, fg=MUTED).pack(anchor="w")

        body = tk.Frame(window, bg=BG)
        body.pack(fill="both", expand=True, padx=24)
        input_panel = tk.Frame(body, bg=PANEL, width=256)
        input_panel.pack(side="left", fill="y", padx=(0, 14))
        input_panel.pack_propagate(False)
        label(input_panel, "Test image", 14, bold=True).pack(anchor="w", padx=16, pady=(15, 8))
        preview = tk.Frame(input_panel, bg=BG, width=220, height=190)
        preview.pack(padx=16)
        preview.pack_propagate(False)
        self.preview = label(preview, "Choose an image", bg=BG, fg=MUTED)
        self.preview.pack(fill="both", expand=True)
        self.source = label(input_panel, "", 10, fg=MUTED, wraplength=216, justify="left")
        self.source.pack(anchor="w", padx=16, pady=(9, 0))
        self.true_label = label(input_panel, "", 11, bold=True)
        self.true_label.pack(anchor="w", padx=16, pady=(3, 8))
        self.sample_button = ttk.Button(input_panel, text="Random CIFAR-10 test image", command=self.random_sample)
        self.sample_button.pack(fill="x", padx=16, pady=(0, 6))
        nav = tk.Frame(input_panel, bg=PANEL)
        nav.pack(fill="x", padx=16, pady=(0, 6))
        self.previous_button = ttk.Button(nav, text="Previous", command=lambda: self.step_sample(-1))
        self.previous_button.pack(side="left", fill="x", expand=True, padx=(0, 3))
        self.next_button = ttk.Button(nav, text="Next", command=lambda: self.step_sample(1))
        self.next_button.pack(side="left", fill="x", expand=True, padx=(3, 0))
        self.upload_button = ttk.Button(input_panel, text="Upload image…", command=self.upload)
        self.upload_button.pack(fill="x", padx=16)

        results = tk.Frame(body, bg=BG)
        results.pack(side="left", fill="both", expand=True)
        label(results, "Predictions", 14, bg=BG, bold=True).pack(anchor="w", pady=(0, 10))
        grid = tk.Frame(results, bg=BG)
        grid.pack(fill="both", expand=True)
        self.cards = {}
        grid.rowconfigure(0, weight=1)
        for column, (key, title, description, color) in enumerate(VARIANTS):
            grid.columnconfigure(column, weight=1, uniform="model")
            card = ModelCard(grid, title, description, color)
            card.frame.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 8, 0))
            self.cards[key] = card
        label(results, "Top 3 classes per model · Percentages are model scores", 10,
              bg=BG, fg=MUTED).pack(anchor="w", pady=(8, 0))
        self.status = label(window, "Loading the three presentation checkpoints…",
                            10, bg=BG, fg=MUTED, wraplength=920, justify="left")
        self.status.pack(anchor="w", padx=24, pady=(8, 14))
        self.set_busy(True)
        self.wait_for(self.executor.submit(Predictor), self.models_ready)

    def set_busy(self, busy):
        for button in (self.sample_button, self.previous_button, self.next_button, self.upload_button):
            button.state(["disabled" if busy else "!disabled"])

    def wait_for(self, future, callback):
        if not future.done():
            self.window.after(40, self.wait_for, future, callback)
            return
        try:
            result = future.result()
        except Exception as error:
            self.status.config(text=str(error))
            self.set_busy(self.predictor is None)
            return
        callback(result)

    def models_ready(self, predictor):
        self.predictor = predictor
        self.random_sample()

    def load_test_data(self):
        if self.dataset is None:
            self.dataset = datasets.CIFAR10(ROOT / "data", train=False, download=False)
        return len(self.dataset)

    def browse(self, choose_index):
        try:
            count = self.load_test_data()
            index = choose_index(count)
            image, target = self.dataset[index]
        except (OSError, RuntimeError) as error:
            self.set_busy(False)
            self.status.config(text=f"CIFAR-10 samples unavailable. You can still upload an image. {error}")
            return
        self.sample_index = index
        self.run_image(image, f"CIFAR-10 test image #{index + 1:,}", CLASSES[target])

    def random_sample(self):
        self.browse(lambda count: random.randrange(count))

    def step_sample(self, direction):
        self.browse(lambda count: 0 if self.sample_index is None else (self.sample_index + direction) % count)

    def upload(self):
        path = filedialog.askopenfilename(
            title="Choose a test image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.gif"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            with Image.open(path) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
        except (OSError, Image.DecompressionBombError) as error:
            self.status.config(text=f"Could not open the image. {error}")
            return
        self.sample_index = None
        self.run_image(image, Path(path).name)

    def run_image(self, image, source, truth=None):
        self.truth = truth
        self.preview_image = ImageTk.PhotoImage(ImageOps.contain(image, (212, 182)))
        self.preview.config(image=self.preview_image, text="")
        self.source.config(text=source)
        self.true_label.config(text=f"True label: {truth.title()}" if truth else "True label unavailable")
        for card in self.cards.values():
            card.clear()
        self.status.config(text="Running all three models…")
        self.set_busy(True)
        self.wait_for(self.executor.submit(self.predictor.predict, image), self.show_predictions)

    def show_predictions(self, predictions):
        for key, values in predictions.items():
            self.cards[key].show(values, self.truth)
        self.status.config(text="Ready · Choose another image to compare predictions.")
        self.set_busy(False)

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.window.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    ModelTester(root)
    root.mainloop()
