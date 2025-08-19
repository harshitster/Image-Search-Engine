import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np


class VGGFeatureExtractor:
    """
    Feature extractor using VGG16 pretrained model.
    Extracts features from the first fully connected layer (fc1).
    """

    def __init__(self, device=None):
        """
        Initialize the VGG16 feature extractor.

        Args:
            device: torch device ('cuda' or 'cpu'). If None, auto-detects.
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        vgg16 = models.vgg16(pretrained=True)

        self.features = vgg16.features
        self.avgpool = vgg16.avgpool

        self.classifier = nn.Sequential(
            vgg16.classifier[0],
        )

        self.features = self.features.to(self.device)
        self.avgpool = self.avgpool.to(self.device)
        self.classifier = self.classifier.to(self.device)

        self.features.eval()
        self.avgpool.eval()
        self.classifier.eval()

        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    def extract_features(self, image):
        """
        Extract normalized features from an image.

        Args:
            image: PIL Image or numpy array (BGR format from cv2)

        Returns:
            numpy array: Normalized feature vector of shape (4096,)
        """
        if isinstance(image, np.ndarray):
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = Image.fromarray(image[:, :, ::-1])
            else:
                image = Image.fromarray(image)

        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            x = self.features(input_tensor)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            features = self.classifier(x)

            features = features / torch.norm(features, dim=1, keepdim=True)

            features = features.cpu().numpy().flatten()

        return features

    def __call__(self, image):
        """Allow the class to be called directly."""
        return self.extract_features(image)
