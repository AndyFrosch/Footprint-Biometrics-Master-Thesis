import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import timm

class FootprintNet(nn.Module):
    def __init__(self, backbone_name: str = "efficientnet_b0", embedding_dim: int = 512):
        super().__init__()
        if backbone_name.startswith("efficientnet"):
            self.backbone = timm.create_model("efficientnet_b0", pretrained=True, num_classes=0)
            in_features = self.backbone.num_features
        elif backbone_name.startswith("mobilenet"):
            self.backbone = timm.create_model("mobilenetv1_100", pretrained=True, num_classes=0)
            in_features = self.backbone.num_features
        elif backbone_name.startswith("shufflenet"):
            self.backbone = models.shufflenet_v2_x1_0(weights="DEFAULT")
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.head = nn.Linear(in_features, embedding_dim)

    def forward_one(self, x):
        features = self.backbone(x)
        embeddings = self.head(features)
        return F.normalize(embeddings, p=2, dim=1)

    def forward(self, anchor, positive, negative):
        anchor_embedding = self.forward_one(anchor)
        positive_embedding = self.forward_one(positive)
        negative_embedding = self.forward_one(negative)
        return anchor_embedding, positive_embedding, negative_embedding

class SquaredTripletLoss(nn.Module):
    
    def __init__(self, margin: float = 0.2):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        d_pos = (anchor - positive).pow(2).sum(dim=1)
        d_neg = (anchor - negative).pow(2).sum(dim=1)
        return F.relu(d_pos - d_neg + self.margin).mean()


    
if __name__ == "__main__":
    x = torch.randn(2, 3, 160, 160)
    for name in ["efficientnet_b0", "mobilenet_v1", "shufflenet_v2"]:
        model = FootprintNet(backbone_name=name, embedding_dim=512)
        emb = model.forward_one(x)
        print(name, emb.shape, emb.norm(dim=1))
