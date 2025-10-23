import argparse
from pathlib import Path
import torch
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

import config
from dataset import load_dataset, build_dataloaders
from model import build_model
from utils import plot_history

def train(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    factor: float
):
    """
    Train a classification model with validation monitoring and LR scheduling.

    Parameters
    ----------
    model : torch.nn.Module
        The initialized model to train. Must output class logits for CrossEntropyLoss.
    train_loader : torch.utils.data.DataLoader
        Dataloader yielding `(images, labels)` batches for training.
    val_loader : torch.utils.data.DataLoader
        Dataloader yielding `(images, labels)` batches for validation.
    device : torch.device
        Target device (e.g., `torch.device('cuda')` or `torch.device('cpu')`).
    epochs : int
        Number of training epochs.
    lr : float
        Initial learning rate for Adam optimizer.
    weight_decay : float
        L2 weight decay (Adam's `weight_decay` parameter).
    patience : int
        Number of validation epochs with no improvement before LR is reduced
        (parameter for `ReduceLROnPlateau`).
    factor : float
        Multiplicative factor to reduce the learning rate when plateauing,
        e.g., `new_lr = lr * factor`.

    Returns
    -------
    history : dict
        Dict with lists for `train_loss`, `train_acc`, `val_loss`, `val_acc`.
    best_weights : dict or None
        A deep copy of the best-performing model's `state_dict()` according to
        the lowest validation loss. Returns `None` if no epoch improves over the initial best.

    Notes
    -----
    - Accuracy is computed as the fraction of correct top-1 predictions.
    - Validation loss is the criterion for model selection and LR scheduling.
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=factor, patience=patience)

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val = float('inf')
    best_weights = None
    model.to(device)

    for epoch in range(epochs):
        print(f'Epoch {epoch+1}/{epochs}')
        # Train
        model.train()
        train_loss = 0.0; train_correct = 0; train_count = 0
        for images, labels in tqdm(train_loader, desc='Training', leave=False):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            pred = outputs.argmax(1)
            train_correct += (pred == labels).sum().item()
            train_count += labels.size(0)

        train_loss /= train_count
        train_acc = train_correct / train_count

        # Val
        model.eval()
        val_loss = 0.0; val_correct = 0; val_count = 0
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc='Validation', leave=False):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                pred = outputs.argmax(1)
                val_correct += (pred == labels).sum().item()
                val_count += labels.size(0)
        val_loss /= val_count
        val_acc = val_correct / val_count

        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f'Train: Loss = {train_loss:.4f} - Acc = {train_acc:.4f} | Val: Loss = {val_loss:.4f} - Acc = {val_acc:.4f}')

        if val_loss < best_val:
            best_val = val_loss
            best_weights = model.state_dict().copy()

    return history, best_weights

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arch', type=str, default='cnn', choices=['cnn','vgg16','mobilenetv2'])
    args = parser.parse_args()

    device = torch.device(config.DEVICE if torch.cuda.is_available() and config.DEVICE=='cuda' else 'cpu')
    train_dir, test_dir = load_dataset()
    train_loader, val_loader, _ = build_dataloaders(train_dir, None, test_dir, config.BATCH_SIZE, config.NUM_WORKERS, config.IMAGE_SIZE, balance="weighted")

    model = build_model(args.arch, num_classes=len(config.CLASS_NAMES)).to(device)
    history, best_weights = train(model, train_loader, val_loader, device,
                              config.EPOCHS, config.LEARNING_RATE, config.WEIGHT_DECAY,
                              config.PATIENCE, config.FACTOR)

    # Save artifacts
    arch = args.arch
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_history(history, config.RESULTS_DIR / 'training_curves.png')
    print(f'Saved training curves to {config.RESULTS_DIR / "training_curves.png"}')
    weights_path = config.WEIGHTS_DIR / f'best_{arch}.pth'
    if best_weights:
        model.load_state_dict(best_weights)
        torch.save(model.state_dict(), weights_path)
        print(f'Saved best weights to {weights_path}')
    else:
        print('No best weights captured.')

if __name__ == '__main__':
    main()
