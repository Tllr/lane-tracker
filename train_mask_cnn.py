import os
import random

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

import cv2
import numpy as np
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt


# ============================================================
# SETTINGS
# ============================================================

GOOD_DIR = "dataset/good"
BAD_DIR = "dataset/bad"

IMAGE_SIZE = 128

# Number of images processed before updating the CNN weights
BATCH_SIZE = 32

# Number of times the CNN will see the entire training dataset
EPOCHS = 50

# Controls how large each weight update is
LEARNING_RATE = 0.001

# Makes dataset splitting reproducible
RANDOM_SEED = 42

# Where the training graph is saved (rewritten after every epoch)
PLOT_PATH = "training_curves.png"

# Open the graph window when training finishes
# (set False on a headless machine / over SSH; the PNG is still saved)
SHOW_PLOT = True


# ============================================================
# DATASET
# ============================================================

class MaskDataset(Dataset):
    """
    Loads our binary masks.

    Labels:
        BAD  = 0
        GOOD = 1
    """

    def __init__(self, good_dir, bad_dir):

        self.samples = []

        # Store all GOOD images with label 1
        for filename in os.listdir(good_dir):
            if filename.lower().endswith((".png", ".jpg", ".jpeg")):
                path = os.path.join(good_dir, filename)
                self.samples.append((path, 1.0))

        # Store all BAD images with label 0
        for filename in os.listdir(bad_dir):
            if filename.lower().endswith((".png", ".jpg", ".jpeg")):
                path = os.path.join(bad_dir, filename)
                self.samples.append((path, 0.0))

        # Shuffle so good/bad masks aren't grouped together
        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        path, label = self.samples[index]

        # Load as grayscale because the mask only has one channel.
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise RuntimeError(f"Could not load image: {path}")

        # Resize every image to the size expected by our CNN.
        # INTER_NEAREST is useful for binary masks because it
        # doesn't create intermediate gray pixels.
        image = cv2.resize(
            image,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        # 0 - 255  ->  0.0 - 1.0
        image = image.astype(np.float32) / 255.0

        # PyTorch Conv2D expects [channels, height, width], and our
        # grayscale image is [height, width], so add the channel dimension.
        image = np.expand_dims(image, axis=0)

        # Convert NumPy array to PyTorch Tensor
        image = torch.from_numpy(image)

        # Label also becomes a tensor
        label = torch.tensor(label, dtype=torch.float32)

        return image, label


# ============================================================
# CNN
# ============================================================

class MaskCNN(nn.Module):

    def __init__(self):

        super().__init__()

        # ----------------------------------------------------
        # FEATURE EXTRACTION
        # ----------------------------------------------------
        # The convolution layers learn patterns in the masks.
        # Early layers may learn simple things (edges, small white
        # regions); later layers combine those into continuous lane
        # markings, noise, lane geometry, broken lines, etc.

        self.features = nn.Sequential(

            # 1 x 128 x 128  ->  8 x 128 x 128
            nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, padding=1),
            nn.ReLU(),

            # 8 x 128 x 128  ->  8 x 64 x 64
            nn.MaxPool2d(2),

            # 8 x 64 x 64  ->  16 x 64 x 64
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),

            # 16 x 64 x 64  ->  16 x 32 x 32
            nn.MaxPool2d(2),

            # 16 x 32 x 32  ->  32 x 32 x 32
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            # 32 x 32 x 32  ->  32 x 16 x 16
            nn.MaxPool2d(2)
        )

        # ----------------------------------------------------
        # CLASSIFICATION
        # ----------------------------------------------------

        self.classifier = nn.Sequential(

            # Average each of the 32 feature maps down to one number.
            # 32 x 16 x 16  ->  32 x 1 x 1
            nn.AdaptiveAvgPool2d((1, 1)),

            # 32 x 1 x 1  ->  32 values
            nn.Flatten(),

            # Convert those 32 learned features into ONE output value.
            # This output is called a LOGIT.
            nn.Linear(32, 1)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        # Remove the extra dimension: [batch, 1] -> [batch]
        return x.squeeze(1)


# ============================================================
# ACCURACY FUNCTION
# ============================================================

def calculate_accuracy(logits, labels):

    # The CNN outputs logits. Sigmoid converts logits into probabilities:
    #   -large -> ~0,   0 -> 0.5,   +large -> ~1
    probabilities = torch.sigmoid(logits)

    # Anything >= 0.5 is classified GOOD.
    predictions = (probabilities >= 0.5).float()

    correct = (predictions == labels).sum().item()

    return correct


# ============================================================
# VALIDATION
# ============================================================

def evaluate(model, loader, loss_function, device):

    # Evaluation mode
    model.eval()

    total_loss = 0
    total_correct = 0
    total_samples = 0

    # We don't need gradients during validation.
    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)

            loss = loss_function(logits, labels)

            total_loss += loss.item() * images.size(0)
            total_correct += calculate_accuracy(logits, labels)
            total_samples += images.size(0)

    average_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return average_loss, accuracy


# ============================================================
# TRAINING GRAPHS
# ============================================================

def plot_history(history, best_epoch=None, save_path=PLOT_PATH, show=False):
    """
    Draws training vs. validation loss (left) and accuracy (right).

    history    : dict with lists "train_loss", "val_loss", "train_acc", "val_acc"
                 (accuracies as fractions 0-1, one entry per finished epoch)
    best_epoch : 1-based epoch of the saved best model, marked with a dashed line
    save_path  : PNG written here every call (so you keep a graph even if
                 training is interrupted)
    show       : open an interactive window (blocks until closed)
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13, 5))

    # ---- loss ----
    ax_loss.plot(epochs, history["train_loss"], label="Training loss", linewidth=2)
    ax_loss.plot(epochs, history["val_loss"], label="Validation loss", linewidth=2)
    ax_loss.set_title("Loss over time")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss (BCE)")

    # ---- accuracy ----
    ax_acc.plot(epochs, [a * 100 for a in history["train_acc"]],
                label="Training accuracy", linewidth=2)
    ax_acc.plot(epochs, [a * 100 for a in history["val_acc"]],
                label="Validation accuracy", linewidth=2)
    ax_acc.set_title("Accuracy over time")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_ylim(0, 100)

    # ---- mark the epoch whose weights were saved as best_mask_cnn.pth ----
    if best_epoch is not None:
        for ax in (ax_loss, ax_acc):
            ax.axvline(best_epoch, color="gray", linestyle="--", alpha=0.7,
                       label=f"Best model (epoch {best_epoch})")

    for ax in (ax_loss, ax_acc):
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)

    if show:
        plt.show()

    plt.close(fig)


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    # Make random operations reproducible
    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    # --------------------------------------------------------
    # CHOOSE CPU OR GPU
    # --------------------------------------------------------

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"\nUsing device: {device}")

    # --------------------------------------------------------
    # LOAD DATASET
    # --------------------------------------------------------

    dataset = MaskDataset(GOOD_DIR, BAD_DIR)

    total_size = len(dataset)

    print(f"\nTotal masks: {total_size}")

    # --------------------------------------------------------
    # SPLIT DATASET
    #
    # 70% training
    # 15% validation
    # 15% testing
    # --------------------------------------------------------

    train_size = int(0.70 * total_size)
    val_size = int(0.15 * total_size)
    test_size = total_size - train_size - val_size

    generator = torch.Generator().manual_seed(RANDOM_SEED)

    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=generator
    )

    print(f"Training:   {len(train_dataset)}")
    print(f"Validation: {len(val_dataset)}")
    print(f"Testing:    {len(test_dataset)}")

    # --------------------------------------------------------
    # DATA LOADERS
    # --------------------------------------------------------

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # --------------------------------------------------------
    # CREATE CNN
    # --------------------------------------------------------

    model = MaskCNN().to(device)

    print("\nCNN Architecture:\n")
    print(model)

    # --------------------------------------------------------
    # HANDLE CLASS IMBALANCE
    # --------------------------------------------------------
    #
    # You currently have roughly:
    #
    # GOOD = 695
    # BAD  = 367
    #
    # Since GOOD is more common, we don't want the CNN to simply learn:
    #
    #       "When unsure, guess GOOD."
    #
    # BCEWithLogitsLoss supports weighting the positive class.
    # Since GOOD = 1, GOOD is our positive class.
    #
    # positive weight:  number_bad / number_good

    num_good = 695
    num_bad = 367

    positive_weight = torch.tensor([num_bad / num_good], device=device)

    # --------------------------------------------------------
    # LOSS FUNCTION
    # --------------------------------------------------------
    #
    # BCEWithLogitsLoss combines Sigmoid + Binary Cross Entropy in a
    # numerically stable operation.
    #
    # IMPORTANT: because BCEWithLogitsLoss already handles sigmoid
    # internally, we DO NOT put sigmoid inside our CNN.

    loss_function = nn.BCEWithLogitsLoss(pos_weight=positive_weight)

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------
    #
    # Adam changes the CNN weights based on the gradients
    # calculated during backpropagation.

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    best_validation_loss = float("inf")
    best_epoch = None

    # One entry is appended per epoch; used for the graphs
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    print("\nStarting training...\n")

    for epoch in range(EPOCHS):

        # Put CNN into training mode
        model.train()

        total_train_loss = 0
        total_train_correct = 0
        total_train_samples = 0

        # ----------------------------------------------------
        # Process one batch at a time
        # ----------------------------------------------------

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            # Clear gradients from previous batch
            optimizer.zero_grad()

            # FORWARD PASS: send the masks through the CNN.
            logits = model(images)

            # CALCULATE LOSS: how wrong the CNN currently is.
            loss = loss_function(logits, labels)

            # BACKPROPAGATION: how each weight contributed to the error.
            loss.backward()

            # UPDATE WEIGHTS: Adam slightly adjusts the CNN weights.
            optimizer.step()

            # Track statistics
            total_train_loss += loss.item() * images.size(0)
            total_train_correct += calculate_accuracy(logits, labels)
            total_train_samples += images.size(0)

        # ----------------------------------------------------
        # Calculate training statistics
        # ----------------------------------------------------

        train_loss = total_train_loss / total_train_samples
        train_accuracy = total_train_correct / total_train_samples

        # ----------------------------------------------------
        # VALIDATION
        #
        # These masks are NOT used to update the CNN. They tell us
        # how well the CNN performs on images it wasn't trained on.
        # ----------------------------------------------------

        val_loss, val_accuracy = evaluate(model, val_loader, loss_function, device)

        # ----------------------------------------------------
        # RECORD HISTORY FOR THE GRAPHS
        # ----------------------------------------------------

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_accuracy)
        history["val_acc"].append(val_accuracy)

        # ----------------------------------------------------
        # DISPLAY TRAINING PROGRESS
        # ----------------------------------------------------

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy * 100:6.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy * 100:6.2f}%"
        )

        # ----------------------------------------------------
        # SAVE BEST MODEL
        #
        # If validation loss improves, save the CNN. This prevents us
        # from simply keeping the final epoch if the model started
        # overfitting.
        # ----------------------------------------------------

        if val_loss < best_validation_loss:

            best_validation_loss = val_loss
            best_epoch = epoch + 1

            torch.save(model.state_dict(), "best_mask_cnn.pth")

            print("    -> Saved new best model")

        # ----------------------------------------------------
        # UPDATE THE GRAPH FILE (no window, just the PNG)
        # ----------------------------------------------------

        plot_history(history, best_epoch=best_epoch, save_path=PLOT_PATH, show=False)

    # ========================================================
    # FINAL TEST
    # ========================================================

    print("\nTraining complete.")

    print("\nLoading best model for final test...")

    model.load_state_dict(
        torch.load("best_mask_cnn.pth", map_location=device)
    )

    test_loss, test_accuracy = evaluate(model, test_loader, loss_function, device)

    print("\n==============================")
    print("FINAL TEST RESULTS")
    print("==============================")

    print(f"Test Loss:     {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

    print("==============================")

    # --------------------------------------------------------
    # FINAL GRAPH
    # --------------------------------------------------------

    print(f"\nTraining graph saved to {PLOT_PATH}")

    if SHOW_PLOT:
        plot_history(history, best_epoch=best_epoch, save_path=PLOT_PATH, show=True)


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
