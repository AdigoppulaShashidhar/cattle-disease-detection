"""
Model Architecture Module
Defines CNN backbones, embedding extractors, and SVM classifiers
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torchvision import models
import numpy as np

from config import *


class CNNBackbone(nn.Module):
    """CNN backbone for feature extraction"""
    
    def __init__(self, backbone_name='efficientnet_b0', num_classes=5, 
                 embedding_dim=EMBEDDING_DIM, dropout=DEFAULT_DROPOUT, pretrained=True):
        super(CNNBackbone, self).__init__()
        
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        
        # Load pretrained backbone
        if 'efficientnet' in backbone_name:
            self.backbone = timm.create_model(backbone_name, pretrained=pretrained)
            in_features = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Identity()
            
        elif 'resnet' in backbone_name:
            if backbone_name == 'resnet50':
                self.backbone = models.resnet50(pretrained=pretrained)
            elif backbone_name == 'resnet101':
                self.backbone = models.resnet101(pretrained=pretrained)
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
            
        elif 'densenet' in backbone_name:
            if backbone_name == 'densenet121':
                self.backbone = models.densenet121(pretrained=pretrained)
            elif backbone_name == 'densenet169':
                self.backbone = models.densenet169(pretrained=pretrained)
            in_features = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Identity()
            
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")
        
        # Embedding layer
        self.embedding = nn.Sequential(
            nn.Linear(in_features, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        # Classification head
        self.classifier = nn.Linear(embedding_dim, num_classes)
        
    def forward(self, x, return_embedding=False):
        """Forward pass"""
        # Extract features
        features = self.backbone(x)
        
        # Get embedding
        embedding = self.embedding(features)
        
        if return_embedding:
            return embedding
        
        # Classify
        logits = self.classifier(embedding)
        
        return logits
    
    def get_embedding(self, x):
        """Extract embedding for SVM"""
        with torch.no_grad():
            embedding = self.forward(x, return_embedding=True)
        return embedding
    
    def freeze_backbone(self):
        """Freeze backbone parameters"""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self, num_layers=-1):
        """Unfreeze backbone parameters"""
        if num_layers == -1:
            # Unfreeze all
            for param in self.backbone.parameters():
                param.requires_grad = True
        else:
            # Unfreeze last N layers
            layers = list(self.backbone.children())
            for layer in layers[num_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross Entropy with Label Smoothing"""
    
    def __init__(self, smoothing=0.1):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
    
    def forward(self, inputs, targets):
        log_probs = F.log_softmax(inputs, dim=-1)
        nll_loss = -log_probs.gather(dim=-1, index=targets.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -log_probs.mean(dim=-1)
        loss = (1 - self.smoothing) * nll_loss + self.smoothing * smooth_loss
        return loss.mean()


def get_loss_function(loss_type='crossentropy', num_classes=5, class_weights=None):
    """Get loss function based on configuration"""
    
    if loss_type == 'crossentropy':
        if class_weights is not None:
            class_weights = torch.FloatTensor(class_weights)
            return nn.CrossEntropyLoss(weight=class_weights)
        return nn.CrossEntropyLoss()
    
    elif loss_type == 'focal':
        alpha = torch.FloatTensor(class_weights) if class_weights is not None else None
        return FocalLoss(alpha=alpha, gamma=TRAINING_CONFIG['focal_gamma'])
    
    elif loss_type == 'label_smoothing':
        return LabelSmoothingCrossEntropy(smoothing=TRAINING_CONFIG['label_smoothing'])
    
    else:
        raise ValueError(f"Unsupported loss type: {loss_type}")


def get_optimizer(model, optimizer_type='adamw', lr=DEFAULT_LR, weight_decay=DEFAULT_WEIGHT_DECAY):
    """Get optimizer based on configuration"""
    
    if optimizer_type == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    elif optimizer_type == 'sgd':
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, 
                               weight_decay=weight_decay, nesterov=True)
    
    elif optimizer_type == 'adam':
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    else:
        raise ValueError(f"Unsupported optimizer type: {optimizer_type}")


def get_scheduler(optimizer, scheduler_type='reduce_on_plateau'):
    """Get learning rate scheduler"""
    
    if scheduler_type == 'reduce_on_plateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=LR_FACTOR,
            patience=LR_PATIENCE,
            min_lr=LR_MIN
        )
    
    elif scheduler_type == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=DEFAULT_EPOCHS,
            eta_min=LR_MIN
        )
    
    elif scheduler_type == 'step':
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=10,
            gamma=0.1
        )
    
    else:
        return None


class ModelEnsemble:
    """Ensemble of multiple models"""
    
    def __init__(self, models, strategy='average_logits'):
        self.models = models
        self.strategy = strategy
    
    def predict(self, x):
        """Ensemble prediction"""
        predictions = []
        
        for model in self.models:
            model.eval()
            with torch.no_grad():
                logits = model(x)
                predictions.append(logits)
        
        if self.strategy == 'average_logits':
            # Average logits
            ensemble_logits = torch.stack(predictions).mean(dim=0)
            return ensemble_logits
        
        elif self.strategy == 'voting':
            # Majority voting
            preds = [torch.argmax(p, dim=1) for p in predictions]
            preds = torch.stack(preds)
            ensemble_pred = torch.mode(preds, dim=0)[0]
            return ensemble_pred
        
        else:
            raise ValueError(f"Unsupported ensemble strategy: {self.strategy}")
    
    def get_embeddings(self, x):
        """Get ensemble embeddings"""
        embeddings = []
        
        for model in self.models:
            model.eval()
            with torch.no_grad():
                emb = model.get_embedding(x)
                embeddings.append(emb)
        
        # Concatenate embeddings
        ensemble_embedding = torch.cat(embeddings, dim=1)
        return ensemble_embedding


if __name__ == "__main__":
    # Test model creation
    print("Testing model architectures...")
    
    for backbone in CNN_BACKBONES:
        print(f"\nTesting {backbone}...")
        model = CNNBackbone(backbone_name=backbone, num_classes=5)
        
        # Test forward pass
        x = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
        logits = model(x)
        embedding = model.get_embedding(x)
        
        print(f"  Input shape: {x.shape}")
        print(f"  Logits shape: {logits.shape}")
        print(f"  Embedding shape: {embedding.shape}")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
