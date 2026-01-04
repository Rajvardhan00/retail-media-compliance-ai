import streamlit as st
import torch
from PIL import Image
import torchvision.transforms as T
import os

# Import the model from src.model
from src.model import ComplianceModel

# Load model
@st.cache_resource
def load_model():
    model = ComplianceModel()
    checkpoint_path = os.path.join("models", "checkpoint_best.pth")
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()
    return model

model = load_model()

# Define transforms (same as training)
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def predict(model, image):
    img = image.convert("RGB")
    x = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = model(x)
        prob = torch.sigmoid(output).item()

    label = "Approved (Compliant)" if prob > 0.5 else "Rejected (Non-Compliant)"
    return prob, label

# -------------------------------
# Streamlit UI
# -------------------------------
st.title(" Retail Media Compliance Checker")
st.write("Upload a creative to check if it meets compliance guidelines.")

uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_column_width=True)

    if st.button("Run Compliance Check"):
        prob, label = predict(model, img)

        st.subheader("🔍 Prediction Result")
        st.write(f"**Result:** {label}")
        st.write(f"**Confidence Score:** {prob:.4f}")
