import torch.nn as nn
from torchvision import models


# This returns a raw ResNet18 model that matches your checkpoint EXACTLY
def ComplianceModel():
    model = models.resnet18(weights=None)  # must be None because checkpoint has its own weights
    model.fc = nn.Linear(512, 1)           # binary classifier head
    return model
