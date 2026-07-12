import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms

# -------------------------------------------------------------
# 1. Grad-CAM for DamageCNN (Image Modality)
# -------------------------------------------------------------
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.hook_a = target_layer.register_forward_hook(self.save_activation)
        self.hook_g = target_layer.register_backward_hook(self.save_gradient)
        
    def save_activation(self, module, input, output):
        self.activations = output.detach()
        
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
        
    def __call__(self, x, class_idx=None):
        self.model.zero_grad()
        output = self.model(x)
        
        if class_idx is None:
            class_idx = torch.argmax(output, dim=1).item()
            
        score = output[0, class_idx]
        score.backward()
        
        # Mean gradients across spatial dimensions (height and width)
        # self.gradients: [batch, channels, H, W]
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True) # [1, channels, 1, 1]
        
        # Weighted combination of activation channels
        # self.activations: [batch, channels, H, W]
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True) # [1, 1, H, W]
        
        # Apply ReLU
        cam = torch.clamp(cam, min=0)
        
        # Normalize between 0 and 1
        cam_min, cam_max = torch.min(cam), torch.max(cam)
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = cam - cam_min
            
        return cam.squeeze().cpu().numpy(), class_idx
        
    def release(self):
        # Remove hooks to avoid memory leaks
        self.hook_a.remove()
        self.hook_g.remove()

def generate_gradcam_overlay(model, image_path, output_path):
    """
    Runs forward/backward pass, computes Grad-CAM, and saves the image overlay.
    """
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    orig_w, orig_h = image.size
    
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    input_tensor = preprocess(image).unsqueeze(0) # [1, 3, 224, 224]
    
    # We target the last block of resnet
    target_layer = model.resnet.layer4
    grad_cam = GradCAM(model, target_layer)
    
    # Enable gradient tracking for backward hook
    input_tensor.requires_grad = True
    model.zero_grad()
    
    cam, class_idx = grad_cam(input_tensor)
    grad_cam.release()
    
    # Upsample the CAM to original image size
    # Let's use matplotlib to overlay
    fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
    ax.imshow(image)
    
    # Interpolate heatmap to fit the image
    ax.imshow(cam, cmap='jet', alpha=0.5, extent=(0, orig_w, orig_h, 0))
    ax.axis('off')
    
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
    plt.close()
    
    return class_idx

# -------------------------------------------------------------
# 2. Perturbation-based Feature Importance (Tabular Modality)
# -------------------------------------------------------------
def explain_fraud(model, raw_features, feature_names):
    """
    Computes a SHAP-like feature importance using perturbation analysis.
    For each feature, shift it by +10% and -10%, check the difference in model predictions,
    and return the relative impact of each feature.
    """
    model.eval()
    base_tensor = torch.tensor([raw_features], dtype=torch.float32)
    with torch.no_grad():
        base_prediction = model(base_tensor).item()
        
    importances = {}
    total_change = 0.0
    
    for i, name in enumerate(feature_names):
        # Perturb feature positive
        feat_pos = list(raw_features)
        feat_pos[i] = raw_features[i] + 0.1  # Add perturbation
        tensor_pos = torch.tensor([feat_pos], dtype=torch.float32)
        
        # Perturb feature negative
        feat_neg = list(raw_features)
        feat_neg[i] = raw_features[i] - 0.1  # Subtract perturbation
        tensor_neg = torch.tensor([feat_neg], dtype=torch.float32)
        
        with torch.no_grad():
            pred_pos = model(tensor_pos).item()
            pred_neg = model(tensor_neg).item()
            
        # Impact is the average absolute change in prediction due to perturbation
        impact = (abs(pred_pos - base_prediction) + abs(pred_neg - base_prediction)) / 2.0
        importances[name] = impact
        total_change += impact
        
    # Normalize to percentages
    explanations = []
    if total_change > 0:
        for name, imp in importances.items():
            percentage = (imp / total_change) * 100
            explanations.append({
                'feature': name,
                'importance': round(percentage, 1),
                'direction': 'positive' if imp > 0 else 'neutral'
            })
    else:
        # Fallback if no change
        for name in feature_names:
            explanations.append({
                'feature': name,
                'importance': round(100.0 / len(feature_names), 1),
                'direction': 'neutral'
            })
            
    # Sort by importance descending
    explanations = sorted(explanations, key=lambda x: x['importance'], reverse=True)
    return explanations
