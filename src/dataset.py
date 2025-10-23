import os
import random
import kagglehub
import numpy as np
from pathlib import Path
from typing import Tuple, Optional

import torch
from torch.utils.data import DataLoader, random_split, Subset, WeightedRandomSampler
from torchvision import transforms, datasets

import config

def set_seed(seed: int = 42):
    """
    Seed all relevant RNGs for reproducibility.

    Parameters
    ----------
    seed : int, default=42
        Seed value applied to Python's `random`, PyTorch CPU, and (if available) all CUDA devices.

    Notes
    -----
    - Deterministic training across different hardware/backends is not guaranteed.
      For stricter determinism, you may also set:
      `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False`,
      which can have a performance impact.
    """
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_dataset():
    """
    Download and prepare the Chest X-ray COVID-19 pneumonia dataset and return paths to train and test directories.

    This function invokes kagglehub.dataset_download to obtain the
    "prashant268/chest-xray-covid19-pneumonia" dataset, then constructs and
    returns the paths to the extracted "Data/train" and "Data/test" subdirectories.

    Returns:
    -------
        tuple[str, str]: A pair (train_dir, test_dir) containing filesystem paths
        to the training and testing directories as strings.

    Example:
    --------
        train_dir, test_dir = load_dataset()
    """
    dataset_path = kagglehub.dataset_download("prashant268/chest-xray-covid19-pneumonia")
    train_dir = Path(os.path.join(dataset_path, "Data/train"))
    test_dir = Path(os.path.join(dataset_path, "Data/test"))
    return train_dir, test_dir

def build_transforms(image_size: int):
    """
    Create training and evaluation transforms.

    The training pipeline applies light augmentations suitable for X-ray images,
    while evaluation uses only resizing and tensor conversion.

    Parameters
    ----------
    image_size : int
        Final (height, width) to which images are resized/cropped.

    Returns
    -------
    (train_transforms, eval_transforms) : Tuple[torchvision.transforms.Compose, torchvision.transforms.Compose]
        - `train_transforms`: resize → random resized crop → horizontal flip →
          small rotation → mild color jitter → to tensor.
        - `eval_transforms`: resize → to tensor.

    Notes
    -----
    - Color jitter is kept small given the grayscale-like nature of X-rays,
      which are often stored as RGB. Adjust with care for your dataset.
    """
    train_transforms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.1, 0.1),
        transforms.ToTensor(),
    ])
    eval_transforms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])
    return train_transforms, eval_transforms

def build_datasets(
    train_dir: Path,
    val_dir: Optional[Path],
    test_dir: Path,
    image_size: int,
    balance: Optional[str] = None,
) -> Tuple[torch.utils.data.Dataset, torch.utils.data.Dataset, torch.utils.data.Dataset]:
    """
    Construct train/val/test datasets with appropriate transforms and optional training-set balancing.

    Parameters
    ----------
    train_dir : pathlib.Path
        Directory containing class subfolders for the training set.
    val_dir : Optional[pathlib.Path]
        Directory containing class subfolders for the validation set. If `None`
        or does not exist, a validation split is taken from `train_dir`.
    test_dir : pathlib.Path
        Directory containing class subfolders for the test set.
    image_size : int
        Final image size used in `build_transforms`.
    balance : {'undersample', 'weighted', None}, optional
        Training-set balancing strategy:
        - 'undersample' : randomly undersample each class to the minority count
                          (creates a balanced `Subset` for the training dataset).
        - 'weighted'    : no change to the dataset here (handled in `build_dataloaders`
                          via `WeightedRandomSampler`).
        - None/'none'   : no balancing.

    Returns
    -------
    (train_ds, val_ds, test_ds) : Tuple[torch.utils.data.Dataset, torch.utils.data.Dataset, torch.utils.data.Dataset]
        PyTorch datasets suitable for wrapping in dataloaders.

    Notes
    -----
    - When `val_dir` is not provided or missing, a 30% portion of the *current*
      training dataset is reserved for validation (`random_split`). The split is
      reproducible if `set_seed` has been called beforehand.
    - Class indices are assigned in alphabetical order of subfolder names by `ImageFolder`.
    - If `balance='undersample'`, the returned `train_ds` will be a `Subset` that is
      class-balanced; `val_ds` and `test_ds` remain unchanged.
    """
    train_tfms, eval_tfms = build_transforms(image_size)

    # Build base training dataset
    base_train = datasets.ImageFolder(train_dir, transform=train_tfms)

    # Build validation (existing or split)
    if val_dir and val_dir.exists():
        val_ds = datasets.ImageFolder(val_dir, transform=eval_tfms)
        train_ds = base_train
    else:
        total = len(base_train)
        val_len = int(0.30 * total)
        train_len = total - val_len
        train_ds, val_ds = random_split(base_train, [train_len, val_len])

    # Test dataset
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tfms)

    # Optional: undersample training set to balance classes
    if balance and str(balance).lower() == "undersample":
        set_seed(config.SEED)

        # Work with absolute indices into the underlying ImageFolder
        if isinstance(train_ds, Subset):
            base = train_ds.dataset
            candidate_indices = list(train_ds.indices)
        else:
            base = train_ds
            candidate_indices = list(range(len(base)))

        # Get labels for all candidate indices
        if hasattr(base, "targets"):
            targets = base.targets
        else:
            # Fallback for older torchvision: derive from samples
            targets = [lbl for _, lbl in base.samples]

        # Group indices by class
        by_class = {}
        for idx in candidate_indices:
            lbl = targets[idx]
            by_class.setdefault(lbl, []).append(idx)

        # Undersample to the minority class count
        min_count = min(len(v) for v in by_class.values())
        balanced_indices = []
        for lbl, idxs in by_class.items():
            balanced_indices.extend(random.sample(idxs, min_count))

        random.shuffle(balanced_indices)
        train_ds = Subset(base, balanced_indices)

    return train_ds, val_ds, test_ds


def build_dataloaders(
    train_dir: Path,
    val_dir: Optional[Path],
    test_dir: Path,
    batch_size: int,
    num_workers: int,
    image_size: int,
    balance: Optional[str] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create PyTorch dataloaders for training, validation, and testing, with optional training-set balancing.

    Parameters
    ----------
    train_dir : pathlib.Path
        Directory containing training images organized in class subfolders.
    val_dir : Optional[pathlib.Path]
        Directory containing validation images; if `None` or non-existent, a split from `train_dir` is used.
    test_dir : pathlib.Path
        Directory containing test images organized in class subfolders.
    batch_size : int
        Number of samples per batch for all splits.
    num_workers : int
        Number of subprocesses to use for data loading. Increase for faster I/O on capable machines.
    image_size : int
        Image size forwarded to `build_transforms`.
    balance : {'undersample', 'weighted', None}, optional
        Training-set balancing strategy:
        - 'undersample' : uses a balanced `Subset` for the training dataset (see `build_datasets`).
        - 'weighted'    : uses `WeightedRandomSampler` to sample classes with equal probability
                          without removing any samples.
        - None/'none'   : no balancing.

    Returns
    -------
    (train_loader, val_loader, test_loader) : Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]
        Dataloaders with shuffling enabled for training (unless a sampler is used) and disabled for validation/test.

    Notes
    -----
    - `pin_memory=True` can improve host-to-device transfer speed when using CUDA.
    - If you see `RuntimeError: received 0 items of ancdata`, try reducing `num_workers` on some platforms.
    - With `balance='weighted'`, `shuffle` is disabled for the training loader because a sampler is provided.
    """
    set_seed(config.SEED)
    train_ds, val_ds, test_ds = build_datasets(
        train_dir, val_dir, test_dir, image_size, balance=balance
    )

    # Build samplers/loaders
    sampler = None
    shuffle = True

    if balance and str(balance).lower() == "weighted":
        # Build sample weights based on inverse class frequency over the training dataset
        if isinstance(train_ds, Subset):
            base = train_ds.dataset
            indices = train_ds.indices
        else:
            base = train_ds
            indices = list(range(len(base)))

        # Obtain labels for selected indices
        if hasattr(base, "targets"):
            targets_all = base.targets
        else:
            targets_all = [lbl for _, lbl in base.samples]
        labels = [targets_all[i] for i in indices]

        class_counts = np.bincount(labels)
        class_weights = 1.0 / np.maximum(class_counts, 1)
        sample_weights = np.array([class_weights[y] for y in labels], dtype=np.float32)

        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        shuffle = False  # when using a sampler, disable shuffle

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader
