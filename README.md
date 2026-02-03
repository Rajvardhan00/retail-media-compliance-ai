# Retail Media Compliance AI

## Overview

Retail Media Compliance AI is a machine learning–based system designed to evaluate whether a retail advertisement creative complies with predefined media and branding guidelines.
The solution combines a deep learning image classification model with an interactive Streamlit web interface for compliance evaluation and demonstration.

This project is intended for educational, analytical, and internal compliance use cases and can be extended for production deployment.

---

## Key Features

- Image-based compliance classification for retail advertisements
- Confidence scoring for each prediction
- Interactive Streamlit web application
- Modular and extensible codebase
- Deep learning model based on a ResNet architecture
- Clear separation of model, application, and configuration layers

---

## Project Structure

retail-media-compliance-ai/
│
├── models/
│ └── checkpoint_best.pth # Trained model weights
│
├── src/
│ └── model.py # ComplianceModel definition
│
├── streamlit_app.py # Streamlit web application
├── requirements.txt # Project dependencies
└── README.md # Project documentation


---

## Model Description

The system uses a ComplianceModel built on a pre-trained ResNet backbone, adapted for binary image classification.

- Input: Retail advertisement image
- Output:
  - Compliance classification (Approved / Rejected)
  - Probability score representing confidence of compliance

The model is optimized for inference and loaded dynamically at runtime.

---

## Installation

### 1. Clone the Repository

git clone https://github.com/yourusername/retail-media-compliance-ai.git
cd retail-media-compliance-ai


### 2. Create and Activate a Conda Environment

conda create -n retailai python=3.10
conda activate retailai


### 3. Install Dependencies

pip install -r requirements.txt


### 4. Verify Model Checkpoint

Ensure the trained model file exists at the following path:

models/checkpoint_best.pth


The checkpoint must match the architecture defined in src/model.py.

---

## Running the Application

Start the Streamlit application using the command below:

streamlit run streamlit_app.py


Once launched, the application will open in your default web browser.

---

## Usage Instructions

1. Upload a retail advertisement image (JPG, JPEG, or PNG).
2. Click Run Compliance Check.
3. The system will display:
   - Compliance decision (Approved or Rejected)
   - Confidence score (range: 0 to 1)

---

## Notes and Limitations

- The model must be trained using the same architecture used during deployment.
- Any changes to the ComplianceModel require retraining and updating the checkpoint file.
- This system is intended for internal evaluation and demonstration purposes.
- Production deployment would require additional validation, monitoring, and governance controls.

---

## License

This project is provided for educational and internal demonstration purposes only.
