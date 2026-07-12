import os
import torch
import numpy as np
from PIL import Image

import models
import xai
import report

def run_tests():
    print("[Test] Starting automated model verification tests...")
    
    # 1. Initialize and train models on synthetic data
    cnn, ann, nlp = models.train_models()
    assert cnn is not None, "DamageCNN failed to initialize"
    assert ann is not None, "FraudANN failed to initialize"
    assert nlp is not None, "TextClassifier failed to initialize"
    print("[Test] Models initialized and trained successfully.")
    
    # 2. Test Image model forward pass & Grad-CAM
    # Create a dummy image
    test_img_path = "test_image.jpg"
    img = Image.new('RGB', (300, 300), color='#1e293b')
    img.save(test_img_path)
    
    gradcam_output_path = "test_gradcam.jpg"
    class_idx = xai.generate_gradcam_overlay(cnn, test_img_path, gradcam_output_path)
    assert class_idx in [0, 1, 2], f"Invalid class index output: {class_idx}"
    assert os.path.exists(gradcam_output_path), "Grad-CAM output image was not saved"
    print(f"[Test] CNN and Grad-CAM execution verified. Damage Class: {class_idx}")
    
    # Clean up test images
    if os.path.exists(test_img_path):
        os.remove(test_img_path)
    if os.path.exists(gradcam_output_path):
        os.remove(gradcam_output_path)
        
    # 3. Test Tabular model forward pass & Perturbation XAI
    # 6 features: Age, YearsLicensed, PastClaims, PolicyLimit, ClaimAmount, VehicleAge
    raw_features = [0.2, 0.15, 0.1, 0.09, 0.009, 0.16]
    feature_names = ['age', 'years_licensed', 'past_claims', 'policy_limit', 'requested_amount', 'vehicle_age']
    
    with torch.no_grad():
        score = ann(torch.tensor([raw_features], dtype=torch.float32)).item()
    print(f"[Test] ANN Fraud Score: {score:.4f}")
    
    explanations = xai.explain_fraud(ann, raw_features, feature_names)
    assert len(explanations) == len(feature_names), "Incorrect number of feature explanations returned"
    assert explanations[0]['feature'] in feature_names, "Feature name missing in explanations"
    print("[Test] Tabular pertubation explanation verified.")
    
    # 4. Test Text model TF-IDF mapping and NLP forward pass
    text = "A major highway collision caused severe frame damage and headlights are broken."
    vec = models.text_to_vector(text)
    assert len(vec) == len(models.VOCABULARY), "Text vector dimension mismatch"
    
    with torch.no_grad():
        outputs = nlp(torch.tensor([vec], dtype=torch.float32))
        pred_class = np.argmax(outputs.numpy())
    print(f"[Test] Text classifier urgency class: {pred_class}")
    
    print("\n[SUCCESS] All models, hooks, and explanation modules run correctly!")

if __name__ == '__main__':
    run_tests()
