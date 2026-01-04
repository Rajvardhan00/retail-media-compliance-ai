import torch
from src.model import ComplianceResNet
from src.utils import load_image_as_tensor
from src.explainability import generate_gradcam_heatmap


def load_trained_model(weights_path):
    model = ComplianceResNet()
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()
    return model


def score_creative(image_path, model):
    """
    Returns compliance probability (0-100).
    """
    img_tensor = load_image_as_tensor(image_path).unsqueeze(0)

    with torch.no_grad():
        logits = model(img_tensor)
        prob = torch.sigmoid(logits).item() * 100

    return prob


def generate_report(image_path, model):
    """
    Produces compliance score + gradcam explanation.
    """
    score = score_creative(image_path, model)
    heatmap = generate_gradcam_heatmap(model, image_path)

    result = {
        "image": image_path,
        "compliance_score": round(score, 2),
        "decision": "PASS" if score >= 60 else "FLAG",
        "heatmap_path": heatmap
    }

    return result
