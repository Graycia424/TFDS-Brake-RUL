"""Shared offline checkpoint loading and validation preprocessing."""

from pathlib import Path


def load_vit_checkpoint(path, device="cpu"):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing ViT checkpoint: {path}")

    import torch
    from src.model_vit import BrakeShoeLifeModel

    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = BrakeShoeLifeModel(freeze_encoder=False, pretrained=False)
        model.load_state_dict(state)
    except Exception as exc:
        raise ValueError(f"Unable to load ViT checkpoint {path}: {exc}") from exc
    return model.to(device).eval()


def vit_transform(training=False, erase=True):
    from torchvision import transforms as T

    ops = [T.Resize((224, 224))]
    if training:
        ops += [T.RandomHorizontalFlip(), T.ColorJitter(brightness=0.3, contrast=0.3)]
    ops += [T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]
    if training and erase:
        ops.append(T.RandomErasing(p=0.2, scale=(0.02, 0.1), value=0))
    return T.Compose(ops)
