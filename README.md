# 😷 Face Mask Detection using Deep Learning and Computer Vision

## 📘 Overview
This project detects whether a person is **wearing a face mask or not** in real-time using **Computer Vision** and **Deep Learning** techniques.  
It uses a **Convolutional Neural Network (CNN)** model trained with **TensorFlow** and integrates with **OpenCV** for live webcam detection.

---

## 🎯 Objectives
- Automatically detect faces with or without masks in real time  
- Assist in enforcing safety protocols in public areas  
- Provide a lightweight and efficient AI solution deployable on any system  

---

## ⚙️ Tools and Technologies Used
| Tool / Library | Purpose |
|-----------------|----------|
| **Python** | Programming Language |
| **TensorFlow / Keras** | Model building and training |
| **OpenCV** | Face detection and real-time video processing |
| **NumPy** | Numerical operations |
| **Matplotlib** | Training visualization (accuracy & loss plots) |
| **Scikit-learn** | Data splitting and model evaluation |

---

## 🧩 Project Structure
Face-Mask-Detection/
│
├── dataset/
│ ├── with_mask/
│ └── without_mask/
│
├── train_mask_detector.py # Script to train the CNN model
├── mask_detector.model # Trained model file
├── detect_mask_video.py # Real-time face mask detection using webcam
├── requirements.txt # Required dependencies
└── README.md # Project documentation


---

## 🧠 Model Description
- **Architecture:** Custom CNN / MobileNetV2  
- **Input:** Face image (224×224 pixels)  
- **Output:** Two classes — `Mask`, `No Mask`  
- **Training:** 20 epochs with 80-20 train-test split  
- **Accuracy:** ~97% (depending on dataset quality)

---

## 🚀 How to Run the Project

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/poobeshpoobesh7/Face-Mask-Detection.git
cd Face-Mask-Detection

2️⃣ Install Dependencies
pip install -r requirements.txt

3️⃣ Train the Model (optional)
python train_mask_detector.py

4️⃣ Run Real-Time Detection
python detect_mask_video.py

📊 Output Example

✅ Mask Detected → Green Bounding Box
❌ No Mask Detected → Red Bounding Box

💡 Future Enhancements

Detect improper mask wearing (below the nose)

Add temperature detection via IoT sensors

Integrate with CCTV or Raspberry Pi for real-time monitoring

📜 Author

Poobesh
AI & Computer Vision Enthusiast 💻
GitHub: @poobeshpoobesh7