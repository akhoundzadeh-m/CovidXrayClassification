from torch import nn
from torchvision import models

class CNN_Model(nn.Module):
    """
    Custom Convolutional Neural Network for chest X-ray classification.

    The architecture consists of six convolutional blocks, each
    composed of:
        Conv2D → MaxPool → BatchNorm → ReLU → Dropout(0.2)

    followed by a fully connected classifier:
        Linear(256*2*2 → 512) → ReLU → Linear(512 → 256) → ReLU → Linear(256 → num_classes)

    Designed for input images of size 150×150. Adjust the classifier’s first layer if using different
    image sizes.

    Parameters
    ----------
    num_classes : int, default=3
        Number of output categories (e.g., ["COVID19", "PNEUMONIA", "NORMAL"]).

    Attributes
    ----------
    block1..block6 : torch.nn.Sequential
        Sequential convolutional blocks that progressively downsample and
        increase feature depth.
    classifier : torch.nn.Sequential
        Fully connected layers mapping flattened features to class logits.

    Example
    -------
    >>> import torch
    >>> model = CNN_Model(num_classes=3)
    >>> x = torch.randn(8, 3, 150, 150)
    >>> out = model(x)
    >>> out.shape
    torch.Size([8, 3])
    """
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.MaxPool2d(2, 2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.MaxPool2d(2, 2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.MaxPool2d(2, 2),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1),
            nn.MaxPool2d(2, 2),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.block5 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.MaxPool2d(2, 2),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.block6 = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.MaxPool2d(2, 2),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256*2*2, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        """
        Forward pass through the CNN.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, 3, H, W), where H and W are
            typically 150×150.

        Returns
        -------
        torch.Tensor
            Raw class logits of shape (batch_size, num_classes).
        """
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

def build_model(arch: str, num_classes: int = 3):
    """
    Factory function for creating models by architecture name.

    Supported architectures:
    - `'cnn'`: custom CNN_Model.
    - `'vgg16'`: pretrained VGG16 (ImageNet weights) with frozen convolutional
      backbone and a new classifier head.
    - `'mobilenetv2'`: pretrained MobileNetV2 with frozen backbone and a
      lightweight classification layer.

    Parameters
    ----------
    arch : str
        Model architecture to load. One of `'cnn'`, `'vgg16'`, or `'mobilenetv2'`.
    num_classes : int, default=3
        Number of output classes in the classification head.

    Returns
    -------
    torch.nn.Module
        Instantiated model ready for training or evaluation.

    Raises
    ------
    ValueError
        If `arch` is not one of the supported names.

    Examples
    --------
    >>> from model import build_model
    >>> model = build_model('vgg16', num_classes=3)
    >>> print(sum(p.numel() for p in model.parameters()) / 1e6, "M parameters")

    Notes
    -----
    - For transfer learning architectures, all feature extraction layers are
      frozen (`requires_grad=False`) by default to train only the classifier.
    - You can unfreeze selected layers for fine-tuning by setting
      `param.requires_grad = True` after model creation.
    """
    arch = arch.lower()
    if arch == 'cnn':
        return CNN_Model(num_classes)
    if arch == 'vgg16':
        m = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        for p in m.features.parameters():
            p.requires_grad = False
        m.classifier = nn.Sequential(
            nn.Linear(25088, 4096), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(4096, 1024), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(1024, num_classes),
        )
        return m
    if arch == 'mobilenetv2':
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        for p in m.parameters():
            p.requires_grad = False
        m.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(m.last_channel, num_classes),
        )
        return m
    raise ValueError(f'Unknown arch: {arch}; you should choose between: cnn, vgg16, mobilenetv2')
