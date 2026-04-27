import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm

# =========================
# CONFIG
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 10
BATCH_SIZE = 2
EPOCHS = 2
LR = 1e-4

DATA_DIR = "./dataset"

# =========================
# DATASET
# =========================
class MaskDataset(Dataset):
    def __init__(self, root):
        self.img_dir = os.path.join(root, "Color_Images")
        self.mask_dir = os.path.join(root, "Segmentation")

        self.ids = os.listdir(self.img_dir)

        self.img_transform = T.Compose([
            T.Resize((256, 256)),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.ids[idx])
        mask_path = os.path.join(self.mask_dir, self.ids[idx])

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        image = self.img_transform(image)
        mask = torch.tensor(
            T.Resize((256, 256))(mask),
            dtype=torch.long
        )

        return image, mask

# =========================
# MODEL (SIMPLE CNN HEAD)
# =========================
class SimpleSegNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 2, stride=2),
            nn.ReLU(),

            nn.ConvTranspose2d(64, num_classes, 2, stride=2)
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

# =========================
# TRAIN FUNCTION
# =========================
def train():
    train_dataset = MaskDataset(os.path.join(DATA_DIR, "train"))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = SimpleSegNet(NUM_CLASSES).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        loop = tqdm(train_loader)

        for imgs, masks in loop:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)

            outputs = model(imgs)

            # 🔥 FIX SIZE MISMATCH HERE
            outputs = F.interpolate(outputs, size=masks.shape[1:], mode="bilinear")

            loss = loss_fn(outputs, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loop.set_description(f"Epoch [{epoch+1}/{EPOCHS}]")
            loop.set_postfix(loss=loss.item())

    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/best_model.pth")
    print("✅ Model saved!")

if __name__ == "__main__":
    train()