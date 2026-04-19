from torchvision.datasets import CIFAR10
from torchvision import transforms

# Optional: normalize like common CIFAR-10 setups
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2023, 0.1994, 0.2010),
    ),
])

train_ds = CIFAR10(root="./data", train=True, download=True, transform=transform)
test_ds = CIFAR10(root="./data", train=False, download=True, transform=transform)

# One sample: image is a Tensor [C,H,W], label is int 0–9
img, label = train_ds[0]