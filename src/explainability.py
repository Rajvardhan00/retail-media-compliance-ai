import cv2
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision import transforms
from PIL import Image
from src.utils import get_preprocess_transform
from src.model import ComplianceResNet


def generate_gradcam_heatmap(model, image_path, output_path=None):
    """
    Generates a GradCAM heatmap and saves the overlayed image.
    """

    target_layer = model.backbone.layer4[-1]

    cam = GradCAM(model=model, target_layers=[target_layer], use_cuda=False)

    rgb_img = np.array(Image.open(image_path).convert("RGB"))
    rgb_float = rgb_img.astype(np.float32) / 255.0

    input_tensor = get_preprocess_transform()(Image.open(image_path)).unsqueeze(0)

    grayscale_cam = cam(input_tensor=input_tensor)[0]

    visual_cam = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

    save_path = image_path.replace(".jpg", "_heatmap.jpg").replace(".png", "_heatmap.png")
    cv2.imwrite(save_path, visual_cam)

    return save_path
