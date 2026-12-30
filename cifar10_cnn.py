"""Day 1: CIFAR-10 image classifier built from scratch (convolution layers).
Works in Colab or Kaggle. Switch on a GPU first."""
import torch, torch.nn as nn
import torchvision, torchvision.transforms as T
from torch.utils.data import DataLoader
from collections import Counter

device = "cuda" if torch.cuda.is_available() else "cpu"
transform = T.ToTensor()   # picture -> tensor 3x32x32, values 0..1

train = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
test = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
print(len(train), len(test), train.classes)
print("per class:", Counter(train.classes[l] for l in train.targets))   # balance check

train_loader = DataLoader(train, batch_size=64, shuffle=True)
test_loader = DataLoader(test, batch_size=64)

model = nn.Sequential(
    nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),   # 32x16x16
    nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),  # 64x8x8
    nn.Flatten(),
    nn.Linear(64 * 8 * 8, 128), nn.ReLU(), nn.Dropout(0.5),
    nn.Linear(128, 10),                      # 10 classes
).to(device)

loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(7):
    model.train()
    total = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        loss = loss_fn(model(images), labels)
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item()
    print(f"epoch {epoch+1}, average loss {total/len(train_loader):.3f}")

model.eval()
correct = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        correct += (model(images).argmax(dim=1) == labels).sum().item()
print(f"accuracy: {correct/len(test):.1%}")
torch.save(model.state_dict(), "cifar_cnn.pt")
