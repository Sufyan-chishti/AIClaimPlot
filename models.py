import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np

# -------------------------------------------------------------
# 1. Image Modality Model: DamageCNN
# -------------------------------------------------------------
class DamageCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Load a pre-trained ResNet18 model
        # We use weights=ResNet18_Weights.DEFAULT in modern torchvision
        try:
            from torchvision.models import resnet18, ResNet18_Weights
            self.resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        except ImportError:
            # Fallback for older torchvision
            self.resnet = models.resnet18(pretrained=True)
            
        # Freeze all layers except layer4 and fc
        for param in self.resnet.parameters():
            param.requires_grad = False
            
        # Get the feature dimension and replace the final fully connected layer
        num_features = self.resnet.fc.in_features
        # 3 classes: 0 - Minor, 1 - Moderate, 2 - Severe
        self.resnet.fc = nn.Linear(num_features, 3)
        for param in self.resnet.fc.parameters():
            param.requires_grad = True
            
    def forward(self, x):
        return self.resnet(x)

# -------------------------------------------------------------
# 2. Tabular Modality Model: FraudANN
# -------------------------------------------------------------
# Inputs (6 features):
# - Age (normalized)
# - Years Licensed (normalized)
# - Past Claims Count (normalized)
# - Policy Coverage Limit (normalized)
# - Claim Amount (normalized)
# - Vehicle Age (normalized)
class FraudANN(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(6, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        return self.model(x)

# -------------------------------------------------------------
# 3. Text Modality Model: TextClassifier (TF-IDF + MLP)
# -------------------------------------------------------------
# Simple TF-IDF Vectorizer
VOCABULARY = [
    'hit', 'crash', 'bump', 'scratch', 'window', 'glass', 'rear', 'front',
    'bumper', 'door', 'police', 'highway', 'parked', 'rain', 'storm',
    'night', 'brake', 'slide', 'wall', 'pole'
]

def text_to_vector(text):
    text_lower = text.lower()
    vector = np.zeros(len(VOCABULARY), dtype=np.float32)
    for i, word in enumerate(VOCABULARY):
        # Calculate a simple frequency count
        vector[i] = text_lower.count(word)
    # L2 normalize
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    return vector

class TextClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(len(VOCABULARY), 10),
            nn.ReLU(),
            # 2 classes: 0 - Low Urgency, 1 - High Urgency
            nn.Linear(10, 2)
        )
        
    def forward(self, x):
        return self.model(x)

# -------------------------------------------------------------
# Synthetic Data Training Helpers (to run at startup)
# -------------------------------------------------------------
def train_models():
    print("[AI Startup] Initializing and training models on synthetic data...")
    
    # 1. Train DamageCNN on a small batch of dummy image data to adjust fc layer
    cnn = DamageCNN()
    cnn.train()
    optimizer_cnn = torch.optim.Adam(cnn.resnet.fc.parameters(), lr=0.01)
    criterion_cnn = nn.CrossEntropyLoss()
    
    # Let's create dummy input: 12 images (3x224x224) and dummy target classes (0, 1, 2)
    # Target 0: minor, Target 1: moderate, Target 2: severe
    dummy_images = torch.randn(12, 3, 224, 224)
    dummy_targets = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2])
    
    for epoch in range(5):
        optimizer_cnn.zero_grad()
        outputs = cnn(dummy_images)
        loss = criterion_cnn(outputs, dummy_targets)
        loss.backward()
        optimizer_cnn.step()
    
    print("[AI Startup] DamageCNN initialized.")

    # 2. Train FraudANN on synthetic tabular data
    # Features: [Age, YearsLicensed, PastClaims, PolicyLimit, ClaimAmount, VehicleAge]
    ann = FraudANN()
    ann.train()
    optimizer_ann = torch.optim.Adam(ann.parameters(), lr=0.01)
    criterion_ann = nn.BCELoss()
    
    # Let's generate 100 samples
    np.random.seed(42)
    X = np.random.rand(100, 6).astype(np.float32)
    # Simple rule: Fraud probability is higher if past claims are high, policy age is low,
    # or claim amount is very close to or exceeds policy limit
    y = []
    for sample in X:
        score = sample[2] * 0.4 + sample[4] * 0.4 - sample[1] * 0.2 + (sample[4] > sample[3]) * 0.3
        y.append(1 if score > 0.4 else 0)
    y = np.array(y, dtype=np.float32).reshape(-1, 1)
    
    X_tensor = torch.tensor(X)
    y_tensor = torch.tensor(y)
    
    for epoch in range(50):
        optimizer_ann.zero_grad()
        outputs = ann(X_tensor)
        loss = criterion_ann(outputs, y_tensor)
        loss.backward()
        optimizer_ann.step()
        
    print("[AI Startup] FraudANN trained.")

    # 3. Train TextClassifier on sample sentences
    nlp = TextClassifier()
    nlp.train()
    optimizer_nlp = torch.optim.Adam(nlp.parameters(), lr=0.01)
    criterion_nlp = nn.CrossEntropyLoss()
    
    # Sample corpus
    corpus = [
        ("I scraped the wall in the parking lot and damaged the bumper", 0), # Low urgency
        ("My window is slightly scratched", 0), # Low urgency
        ("Just a minor bump in the driveway", 0), # Low urgency
        ("A heavy storm caused a branch to fall on my car door", 0), # Low urgency
        ("I had a major head-on collision on the highway and the car is smoking", 1), # High urgency
        ("Multiple cars crashed on the highway in heavy rain, help requested", 1), # High urgency
        ("A truck hit my parked car at night and the police is here", 1), # High urgency
        ("Brakes failed and I crashed into a pole at high speed", 1) # High urgency
    ]
    
    X_nlp = np.array([text_to_vector(text) for text, label in corpus])
    y_nlp = np.array([label for text, label in corpus])
    
    X_nlp_tensor = torch.tensor(X_nlp)
    y_nlp_tensor = torch.tensor(y_nlp, dtype=torch.long)
    
    for epoch in range(40):
        optimizer_nlp.zero_grad()
        outputs = nlp(X_nlp_tensor)
        loss = criterion_nlp(outputs, y_nlp_tensor)
        loss.backward()
        optimizer_nlp.step()
        
    print("[AI Startup] TextClassifier trained.")
    
    # Put all models in evaluation mode
    cnn.eval()
    ann.eval()
    nlp.eval()
    
    return cnn, ann, nlp
