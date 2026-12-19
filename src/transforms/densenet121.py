import torch
from torchvision.transforms import v2

gray_224 = v2.Compose([
    v2.Resize((224, 224)),
    v2.Grayscale(num_output_channels=1),
    v2.ToDtype(torch.float32, scale=True),
    v2.Lambda(lambda x: x * 2048 - 1024)
])