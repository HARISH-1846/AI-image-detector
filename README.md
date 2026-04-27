# AI vs Real Face Detector 🛡️

A deep learning-based image forensic tool designed to distinguish between real human faces and AI-generated ones (e.g., GANs, Stable Diffusion). This project features a modern, clean Streamlit interface for easy image analysis.

## ✨ Features

- **Real-time Detection**: Upload any face image (JPG, PNG, WEBP) and get instant results.
- **High Accuracy**: Built on the MobileNetV2 architecture with fine-tuned weights for forensic analysis.
- **Visual Confidence**: Dynamic progress bars showing the model's confidence for both "AI Generated" and "Real Photo" classifications.
- **Modern UI**: A premium, light-themed interface with smooth transitions and responsive design.
- **Forensic Reporting**: Command-line tool for detailed model evaluation and threshold sensitivity analysis.

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- Git

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/HARISH-1846/AI-image-detector.git
   cd AI-image-detector
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. (Optional) Place your `model.h5` in the root directory if it's not already there.

### Running the Application

Launch the Streamlit web interface:
```bash
streamlit run app.py
```

### Model Evaluation

To evaluate the model's performance on your dataset and generate a report:
```bash
python evaluate_model.py
```

## 🛠️ Tech Stack

- **Frontend**: Streamlit (with custom CSS)
- **Deep Learning**: TensorFlow / Keras (MobileNetV2)
- **Image Processing**: Pillow (PIL), NumPy
- **Evaluation**: Scikit-Learn

## 📂 Project Structure

- `app.py`: Main Streamlit application.
- `train_model.py`: Script for training and fine-tuning the detector.
- `evaluate_model.py`: Comprehensive evaluation script for accuracy and metrics.
- `requirements.txt`: Python dependencies.
- `.gitignore`: Excludes datasets, binary models, and local caches.

## 🤝 Contributing

Feel free to fork this project, open issues, and submit pull requests. For major changes, please open an issue first to discuss what you would like to change.

## 📝 License

Distributed under the MIT License. See `LICENSE` for more information.
