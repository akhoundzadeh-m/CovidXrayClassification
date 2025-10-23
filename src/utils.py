from pathlib import Path
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import torch
from torch import nn

def plot_history(history: Dict[str, List[float]], out_path: Path=None):
    """
    Plot training/validation loss curves, display them, and optionally save them to disk.

    Parameters
    ----------
    history : dict[str, list[float]]
        Training history containing at least the keys:
        - 'train_loss': list of per-epoch training losses.
        - 'val_loss'  : list of per-epoch validation losses.
    out_path : pathlib.Path, optional
        If provided, the figure is saved to
        ``out_path'`` with tight layout and 150 dpi.
        The plot is displayed with ``plt.show()`` regardless of whether it is saved.

    Returns
    -------
    None
        The function displays a matplotlib figure and closes it after saving (if requested).

    Examples
    --------
    >>> history = {
    ...     'train_loss': [0.9, 0.6, 0.4],
    ...     'val_loss':   [1.0, 0.7, 0.5],
    ... }
    >>> from pathlib import Path
    >>> plot_history(history, Path('results/training_curves.png'))
    """
    plt.figure(figsize=(10,4))
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.legend()
    if out_path:
        plt.savefig(out_path.parent, bbox_inches='tight', dpi=150)
    plt.show()
    plt.close()

class GradCAM:
    """
    Minimal Grad-CAM implementation for convolutional neural networks.

    This class computes class activation maps (heatmaps) indicating which spatial
    regions of an input image contributed most to the model's predicted (or a
    specified) class.

    Parameters
    ----------
    model : torch.nn.Module
        The full model used for inference. Must produce class logits on forward pass.
    target_layer : torch.nn.Module
        The convolutional layer whose feature maps will be used to compute Grad-CAM
        (typically the last convolutional layer). Forward and backward hooks are
        registered on this layer.

    Attributes
    ----------
    model : torch.nn.Module
        Reference to the model.
    target_layer : torch.nn.Module
        The layer on which hooks are attached.
    activations : torch.Tensor or None
        Saved forward activations from `target_layer` with shape (N, C, H, W).
    gradients : torch.Tensor or None
        Saved gradients of the class score w.r.t. the activations with shape (N, C, H, W).

    Notes
    -----
    - The returned CAM has shape (N, 1, H, W) where H and W match the target layer's
      spatial resolution. If you need to overlay on the original image, upsample
      (e.g., with `torch.nn.functional.interpolate`) to the input resolution.
    - Positive gradients are emphasized via ReLU, following the Grad-CAM formulation.
    - Hooks are registered in the constructor; create a new instance if you change
      the `target_layer`.

    Examples
    --------
    >>> import torch
    >>> from model import build_model
    >>> model = build_model('cnn', num_classes=3).eval()
    >>> target_layer = model.block6[0]  # last Conv2d in the custom CNN
    >>> gradcam = GradCAM(model, target_layer)
    >>> x = torch.randn(1, 3, 150, 150)
    >>> cam = gradcam(x)  # shape: (1, 1, H, W), normalized to [0, 1]
    """
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        """
        Save activations from the target layer during the forward pass.

        Parameters
        ----------
        module : torch.nn.Module
            The target layer.
        inp : tuple
            Layer inputs.
        out : torch.Tensor
            Layer output feature maps of shape (N, C, H, W).
        """
        self.activations = out.detach()

    def _backward_hook(self, module, grad_in, grad_out):
        """
        Save gradients of the target class score w.r.t. the target layer output.

        Parameters
        ----------
        module : torch.nn.Module
            The target layer.
        grad_in : tuple
            Gradients w.r.t. the layer inputs.
        grad_out : tuple
            Gradients w.r.t. the layer outputs; we take `grad_out[0]` with shape (N, C, H, W).
        """
        self.gradients = grad_out[0].detach()

    def __call__(self, x, class_idx=None):
        """
        Compute the Grad-CAM heatmap for the predicted or specified class.

        Parameters
        ----------
        x : torch.Tensor
            Input batch of images with shape (N, 3, H, W).
        class_idx : torch.Tensor, optional
            Class indices for which to compute CAM, shape (N,). If `None`, uses
            the model's argmax prediction per sample.

        Returns
        -------
        cam : torch.Tensor
            Normalized class activation maps with shape (N, 1, H_cam, W_cam),
            where H_cam and W_cam are the spatial dimensions of `target_layer`'s output.

        Steps
        -----
        1) Forward pass to collect activations and logits.
        2) Select target class scores.
        3) Backward pass to collect gradients.
        4) Global-average-pool gradients → channel weights.
        5) Weighted sum of activations across channels.
        6) ReLU and min-max normalization to [0, 1].
        """
        self.model.zero_grad()
        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=1)
        score = logits[torch.arange(logits.size(0)), class_idx]
        score.sum().backward()
        weights = self.gradients.mean(dim=(2,3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam
