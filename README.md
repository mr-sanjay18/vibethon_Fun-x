🚧 Offroad Image Segmentation System
📌 Overview

This project focuses on building a deep learning-based semantic segmentation system for off-road environments. The model classifies each pixel in an image into categories such as mud, grass, gravel, water, and obstacles, helping autonomous systems better understand unstructured terrains.

🎯 Objectives
Perform pixel-wise classification of off-road scenes
Train a segmentation model using labeled datasets
Evaluate performance using metrics like IoU (Intersection over Union)
Generate visual outputs for analysis and comparison
🧠 Model Architecture

The current implementation uses a CNN-based encoder-decoder architecture:

Encoder: Extracts spatial features from input images
Decoder: Upsamples features to generate segmentation masks
Output: Pixel-wise classification into multiple terrain classes
📂 Project Structure
Offroad_Project/
│
├── train_segmentation.py        # Training script
├── test_segmentation.py         # Testing & inference
│
├── dataset/
│   ├── train/
│   │   ├── Color_Images/
│   │   └── Segmentation/
│   │
│   ├── val/
│   │   ├── Color_Images/
│   │   └── Segmentation/
│
├── test/
│   └── Color_Images/
│
├── models/                      # Saved models (.pth)
└── predictions/                # Output predictions
⚙️ Installation
1️⃣ Create Environment
conda create -n hackathon python=3.10 -y
conda activate hackathon
2️⃣ Install Dependencies
pip install torch torchvision torchaudio
pip install opencv-python matplotlib tqdm pillow numpy
🚀 Usage
▶️ Train the Model
python train_segmentation.py

👉 Saves trained model in:

models/best_model.pth
▶️ Run Inference
python test_segmentation.py

👉 Outputs saved in:

predictions/
📊 Evaluation Metrics
Mean IoU (Intersection over Union)
Pixel Accuracy
Per-class segmentation performance
📸 Output Examples
Raw segmentation masks
Colored masks
Side-by-side comparisons
⚠️ Current Limitations
Low IoU score (~0.03–0.04) indicates need for improvement
Training on CPU is slow
Basic architecture (can be improved using advanced models like UNet or transformers)
🔥 Future Improvements
Integrate DINOv2 / Transformer-based backbone
Improve dataset preprocessing & augmentation
Use GPU acceleration for faster training
Hyperparameter tuning for better accuracy
Add real-time segmentation capability
🏆 Hackathon Highlights
End-to-end deep learning pipeline implemented
Handles real-world off-road dataset
Demonstrates practical application of computer vision
👨‍💻 Author

Sanjay H

📜 License

This project is for educational and research purposes.
