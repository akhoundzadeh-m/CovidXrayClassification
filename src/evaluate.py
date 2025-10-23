import argparse
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

import config
from dataset import build_dataloaders
from model import build_model

def plot_confusion_matrix(cm, classes, out_path: Path=None):
    """
    Plot and optionally save a confusion matrix heatmap.

    Parameters
    ----------
    cm : np.ndarray
        Confusion matrix of shape (num_classes, num_classes), where rows are
        true labels and columns are predicted labels.
    classes : list[str]
        List of class names corresponding to the matrix indices.
    out_path : pathlib.Path, optional
        If provided, the heatmap is saved to this file (e.g., 'results/confusion_matrix.png').

    Returns
    -------
    None
        Displays the confusion matrix and optionally saves it as an image file.

    Example
    -------
    >>> import numpy as np
    >>> from pathlib import Path
    >>> cm = np.array([[50, 2, 3], [4, 45, 1], [5, 0, 60]])
    >>> plot_confusion_matrix(cm, ['COVID19', 'PNEUMONIA', 'NORMAL'], Path('results/cm.png'))
    """
    plt.figure(figsize=(5,5))
    sns.heatmap(cm, annot=True, fmt='d', cbar=False, xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.title('Confusion Matrix')
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.show()
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arch', type=str, default='cnn', choices=['cnn','vgg16','mobilenetv2'])
    parser.add_argument('--weights', type=str, required=True, help='Path to model weights .pth')
    args = parser.parse_args()

    device = torch.device(config.DEVICE if torch.cuda.is_available() and config.DEVICE=='cuda' else 'cpu')
    _, _, test_loader = build_dataloaders(config.BATCH_SIZE, config.NUM_WORKERS, config.IMAGE_SIZE)

    model = build_model(args.arch, num_classes=len(config.CLASS_NAMES)).to(device)
    state = torch.load(args.weights, map_location=device)
    model.load_state_dict(state)
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    print('Classification Report:\n')
    print(classification_report(all_labels, all_preds, target_names=config.CLASS_NAMES))

    cm = confusion_matrix(all_labels, all_preds)
    plot_confusion_matrix(cm, config.CLASS_NAMES, config.RESULTS_DIR / 'confusion_matrix.png')

if __name__ == '__main__':
    main()
