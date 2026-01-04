Retail Media Compliance AI

This repository contains a machine learning system designed to evaluate whether a retail advertisement creative complies with predefined media guidelines. The solution includes a Streamlit-based web interface and a PyTorch classification model.

Features

Image-based compliance classification

Confidence scoring for each prediction

Streamlit web application for user interaction

Modular codebase suitable for extension and integration

ResNet-based deep learning architecture

Project Structure
retail-media-compliance-ai/
│
├── models/
│   └── checkpoint_best.pth          # Trained model weights
│
├── src/
│   └── model.py                     # ComplianceModel definition
│
├── streamlit_app.py                 # Streamlit UI application
├── requirements.txt                 # Project dependencies
└── README.md                        # Documentation

Model Overview

The ComplianceModel uses a pre-trained ResNet backbone adapted for binary classification.
It outputs a probability score representing the likelihood of compliance.

Installation

Follow the instructions below to run the application locally.

1. Clone the repository
git clone https://github.com/yourusername/retail-media-compliance-ai.git
cd retail-media-compliance-ai

2. Create and activate a conda environment
conda create -n retailai python=3.10
conda activate retailai

3. Install dependencies
pip install -r requirements.txt

4. Verify model placement

Ensure that the following file exists:

models/checkpoint_best.pth


The checkpoint must match the architecture defined in src/model.py.

Running the Application

Launch the Streamlit interface:

streamlit run streamlit_app.py


Once started, the application will open in a web browser.

Usage Instructions

Upload any retail advertisement image (JPG, JPEG, PNG).

Click Run Compliance Check.

The model will output:

Compliance prediction (Approved or Rejected)

Confidence score (0–1 range)

Notes

The model must be trained using the same architecture used in deployment.

If modifying the ComplianceModel architecture, the checkpoint file must be retrained or updated accordingly.

The system is intended for internal evaluation and may be extended for production use.

License

This project is for educational and internal demonstration purposes.