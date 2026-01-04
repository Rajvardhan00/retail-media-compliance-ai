import torch
from PIL import Image
from torchvision import transforms


# Preprocessing transformation used during training & inference
def get_preprocess_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], 
            std=[0.229, 0.224, 0.225]
        )
    ])


def load_image_as_tensor(path):
    img = Image.open(path).convert("RGB")
    transform = get_preprocess_transform()
    return transform(img)
