# ClaimPilot: Multimodal AI Car Insurance Claim Co-Pilot

**ClaimPilot** is a state-of-the-art **Multimodal AI Insurance Claim Co-Pilot** designed to automate and streamline the auto-insurance claims processing and auditing workflow. The platform leverages Deep Learning and Natural Language Processing to fuse three distinct data modalities in real-time, providing visual and tabular explainability while keeping humans in the loop.

---

## 🚀 Key Features

* **Visual Damage Classification (CNN):** Fine-tuned PyTorch `ResNet18` network that classifies vehicle damage severity (Minor, Moderate, Severe) from uploaded photos.
* **Explainable AI (Grad-CAM):** Automatically generates a spatial heatmap overlay on the damage photo, highlighting the exact pixels the convolutional layer activated on.
* **Neural Fraud Detection (ANN):** A Multi-Layer Perceptron (MLP) that evaluates customer profiles (age, years licensed, policy limit, requested payout, past claims) to calculate a **Fraud Risk Score**.
* **Perturbation-Based Explanations (Tabular XAI):** Calculates and displays the relative contribution percentage of each claimant feature towards the final fraud risk.
* **Accident Urgency Classification (NLP):** Assesses the claimant's written accident statement for urgency (High vs. Low) and liability.
* **Human-in-the-Loop (HITL) Workflow:** An interactive auditor dashboard that allows claims adjusters to override AI classification severity, adjust payouts, log review comments, and instantly export a professional **PDF Audit Report**.

---

## 🛠️ Technology Stack

* **Backend:** Python, Flask
* **Machine Learning:** PyTorch, Torchvision
* **Explainable AI (XAI):** Matplotlib, NumPy
* **Report Generation:** ReportLab (PDF Compiler)
* **Frontend:** Vanilla HTML5, CSS3 (Glassmorphism layout), Modern JavaScript (ES6)

---

## 📂 Project Structure

```
car-insurance-copilot/
├── app.py                     # Flask backend & API routing
├── models.py                  # PyTorch model architectures (CNN, ANN, NLP)
├── xai.py                     # Grad-CAM hooks and tabular perturbations
├── report.py                  # reportlab PDF report generation
├── templates/
│   └── index.html             # Single Page App Dashboard
├── static/
│   ├── css/
│   │   └── styles.css         # Premium Glassmorphism styling
│   └── js/
│       └── app.js             # Form uploads, AJAX triggers, and state management
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation (this file)
```

---

## ⚙️ Installation & Running Locally

### 1. Clone the repository:
```bash
git clone https://github.com/your-username/car-insurance-copilot.git
cd car-insurance-copilot
```

### 2. Install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Run the application:
```bash
python app.py
```

### 4. Access the web app:
Open your browser and navigate to **http://127.0.0.1:5000**
