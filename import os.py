import os
import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from train_segmentation import SimpleSegNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 10

TEST_DIR = "./test/Color_Images"
MODEL_PATH = "./models/best_model.pth"

transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor()
])

def test():
    model = SimpleSegNet(NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    os.makedirs("predictions", exist_ok=True)

    images = os.listdir(TEST_DIR)

    for img_name in tqdm(images):
        img_path = os.path.join(TEST_DIR, img_name)

        img = Image.open(img_path).convert("RGB")
        input_tensor = transform(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            output = model(input_tensor)
            pred = torch.argmax(output, dim=1).squeeze().cpu().numpy()

        plt.imsave(f"predictions/{img_name}", pred)

    print("✅ Predictions saved!")

if __name__ == "__main__":
    test()