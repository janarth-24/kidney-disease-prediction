import torch
import torch.nn as nn
from torchvision import models

class CKDMultimodalFusion(nn.Module):
    def __init__(self, num_tabular_features=24, num_classes=2):
        super(CKDMultimodalFusion, self).__init__()
        
        # 1. Image Branch (MobileNetV2 feature extractor)
        mobilenet = models.mobilenet_v2(pretrained=False)
        # We strip the final classifier layer to just get the 1280-dimensional feature vector
        self.image_branch = mobilenet.features
        
        self.image_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.image_fc = nn.Sequential(
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # 2. Clinical Tabular Branch (MLP)
        self.tabular_branch = nn.Sequential(
            nn.Linear(num_tabular_features, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # 3. Fusion Block (Concatenates image 256 + tabular 128 = 384)
        self.fusion = nn.Sequential(
            nn.Linear(256 + 128, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, image_tensor, tabular_tensor):
        # Image features
        img_features = self.image_branch(image_tensor)
        img_features = self.image_pool(img_features)
        img_features = torch.flatten(img_features, 1)
        img_features = self.image_fc(img_features)
        
        # Tabular features
        tab_features = self.tabular_branch(tabular_tensor)
        
        # Fusion
        combined = torch.cat((img_features, tab_features), dim=1)
        output = self.fusion(combined)
        
        return output

# Singleton instance
MULTIMODAL_MODEL = None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_multimodal_model():
    global MULTIMODAL_MODEL
    if MULTIMODAL_MODEL is None:
        MULTIMODAL_MODEL = CKDMultimodalFusion()
        # Note: Since we don't have a pre-trained multimodal dataset locally to load weights from,
        # we will run inference on the dynamically initialized weights for prototype demonstration.
        MULTIMODAL_MODEL.to(DEVICE)
        MULTIMODAL_MODEL.eval()
    return MULTIMODAL_MODEL
