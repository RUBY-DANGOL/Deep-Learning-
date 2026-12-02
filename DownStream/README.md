# CIFAR-10 transfer learning with ResNet-18

This project compares three ways to train ResNet-18 for CIFAR-10 image classification. The presentation notebook contains the completed experiment, and the desktop model tester lets you compare all three trained models on the same image.

## Demo

![CIFAR-10 Model Tester comparing predictions for an uploaded cat photo. The scratch model predicts frog, while the frozen and fine-tuned models predict cat.](assets/model-tester-demo.png)

All three models see the same uploaded photo. The frozen-backbone and fine-tuned models predict **cat**, while the model trained from scratch predicts **frog**.

## Project files

| File | What it contains |
|---|---|
| [ResNet18_CIFAR10_Presentation.ipynb](ResNet18_CIFAR10_Presentation.ipynb) | Reduced-data experiment with saved training logs, learning curves, test scores, and example predictions. Start here for the presentation or to recreate the app checkpoints. |
| [ResNet18_CIFAR10_Transfer_Learning.ipynb](ResNet18_CIFAR10_Transfer_Learning.ipynb) | Original workflow using 224 × 224 inputs and a larger dataset split. |
| [ResNet18_CIFAR10_Transfer_Learning_Executed.ipynb](ResNet18_CIFAR10_Transfer_Learning_Executed.ipynb) | Executed copy of the original workflow, with its own experiment settings and results. |
| [model_tester.py](model_tester.py) | Tkinter desktop app for comparing predictions from the presentation checkpoints. |

## Setup

Open a terminal in the `DownStream` folder. The project was run with Python 3.14 on Windows. Install the Python dependencies into the environment you will use for both the notebook and the app.

```powershell
python -m pip install torch torchvision numpy matplotlib pillow nbconvert ipykernel
```

The app also requires Tkinter. Run `python -m tkinter` to check that your Python installation has it. The notebook uses a CUDA GPU with mixed precision when the installed PyTorch build detects one. Otherwise it trains on the CPU. The desktop app runs inference on the CPU.

## Run the notebook and open the tester

1. Open `ResNet18_CIFAR10_Presentation.ipynb` in VS Code or Jupyter to view the saved outputs.
2. If you need the model checkpoints, run all cells in that notebook. The first run downloads CIFAR-10 into `data/` and caches the pretrained ImageNet weights. Keep `RUN_SCRATCH = True` to generate all three checkpoints in `checkpoints_presentation/`.
3. Start the app from the project folder.

```powershell
python model_tester.py
```

You can also execute the notebook from the terminal and save new outputs in the same file. Close the notebook tab first and reopen it after the command completes so the editor loads the new outputs.

```powershell
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 ResNet18_CIFAR10_Presentation.ipynb
```

The tester opens with a random image from the official CIFAR-10 test split. Use **Previous**, **Next**, or **Random CIFAR-10 test image** to browse. Use **Upload image** to try a local photo. Each card displays the model's top three classes and their softmax scores. CIFAR-10 samples show the true label and whether the top prediction matches it. Uploaded photos have no supplied true label. All three models always choose from the same ten CIFAR-10 classes, so an out-of-category image still receives a class prediction.

The tester expects `resnet18_scratch.pth`, `resnet18_frozen.pth`, and `resnet18_finetune.pth` in `checkpoints_presentation/`. It uses the same 96 × 96 resizing and ImageNet normalization as the presentation notebook. If CIFAR-10 is unavailable locally, uploads still work once the checkpoints are present.

## Experiment

The presentation notebook uses a seeded, class-balanced subset. It selects 500 training, 100 validation, and 200 test images per class, for totals of **5,000 training**, **1,000 validation**, and **2,000 test** images. Training and validation are disjoint samples from the official training split. The test sample comes from the official test split. All images are resized to 96 × 96 and normalized with ImageNet statistics. Only the training images are randomly flipped.

The original ImageNet classifier is replaced by a linear layer that maps 512 features to the ten CIFAR-10 classes. Each model trains for three epochs with batches of up to 64 images, the AdamW optimizer, and cross-entropy loss.

| Approach | Starting weights | What learns | Learning rate |
|---|---|---|---:|
| From scratch | Random | Entire model | 0.001 |
| Frozen backbone | ImageNet-pretrained backbone | New classifier only | 0.001 |
| Full fine-tuning | ImageNet-pretrained backbone | Entire model | 0.0001 |

The backbone is the feature extractor. Freezing it keeps all its weights and batch-normalization statistics fixed. In the usual ResNet-18 layer count, that leaves 17 main layers frozen and one classifier layer trainable. The classifier has `(512 + 1) × 10 = 5,130` trainable parameters, including biases.

After each epoch, the notebook records training and validation loss and accuracy. It saves the checkpoint with the highest validation accuracy for each approach, evaluates those checkpoints on the shared test subset, and displays example predictions from the validation-selected model.

## Saved presentation results

| Model | Best validation accuracy | Held-out test accuracy |
|---|---:|---:|
| From scratch | 49.50% | 48.25% |
| Frozen backbone | 77.10% | 77.80% |
| Full fine-tuning | **86.70%** | **85.25%** |

Full fine-tuning at epoch 3 achieved the highest validation accuracy. These results describe the three-epoch run on reduced CIFAR-10 subsets. Results may vary when rerunning with different hardware or settings.

## Git and generated files

The notebooks, their embedded outputs, and the app source can be committed. Downloaded datasets, model checkpoints, virtual environments, and local caches are ignored. On a fresh checkout, run the presentation notebook to regenerate the files the tester needs.
