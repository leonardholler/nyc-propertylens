"""Frozen image encoders: ImageNet ResNet-18 (512-d, as proposed) and CLIP ViT-B/32 (512-d).

For overhead (aerial) images, orientation carries no meaning, so features can be averaged over
the four 90-degree rotations (test-time augmentation)."""
import numpy as np
import torch
from PIL import Image

torch.set_num_threads(2)


class Encoder:
    def __init__(self, name):
        self.name = name
        if name == "resnet18":
            from torchvision.models import resnet18, ResNet18_Weights
            w = ResNet18_Weights.DEFAULT
            m = resnet18(weights=w)
            m.fc = torch.nn.Identity()
            self.model, self.pre = m.eval(), w.transforms()
        elif name == "clip":
            import open_clip
            m, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
            self.model, self.pre = m.eval(), pre
        else:
            raise ValueError(name)

    @torch.no_grad()
    def embed(self, images, rotations=1, batch=64):
        """images: list of PIL images. Returns float32 array (n, 512)."""
        out = []
        for i in range(0, len(images), batch):
            chunk = images[i:i + batch]
            acc = None
            for k in range(rotations):
                x = torch.stack([self.pre(im.rotate(90 * k)) for im in chunk])
                f = self.model(x) if self.name == "resnet18" else self.model.encode_image(x)
                acc = f if acc is None else acc + f
            out.append((acc / rotations).numpy().astype(np.float32))
        return np.concatenate(out)


def load(path):
    return Image.open(path).convert("RGB")
