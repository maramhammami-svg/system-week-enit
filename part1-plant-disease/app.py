import os
import io
import base64
import numpy as np
from flask import Flask, render_template, request, jsonify
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms, models

template_dir = os.path.abspath('templates')
app = Flask(__name__, template_folder=template_dir)

# ──────────────────────────────────────────────
#  CONFIGURATION
# ──────────────────────────────────────────────
MODEL_PATH  = r".\plant_model_trained.pth"   # ⚠️ nom de ton fichier .pth
IMG_SIZE    = (64, 64)                  # même taille qu'à l'entraînement
CLASS_NAMES = ["Healthy", "Powdery", "Rust"]
NUM_CLASSES = 3

CLASS_INFO = {
    "Healthy": {
        "icon": "🌿",
        "color": "#2ecc71",
        "description": "La feuille est en bonne santé. Aucun traitement nécessaire.",
        "conseil": "Continuez l'entretien habituel de vos plantes."
    },
    "Powdery": {
        "icon": "🍂",
        "color": "#e67e22",
        "description": "Oïdium détecté — maladie fongique formant une poudre blanche.",
        "conseil": "Appliquez un fongicide à base de soufre. Améliorez la ventilation."
    },
    "Rust": {
        "icon": "🔴",
        "color": "#e74c3c",
        "description": "Rouille détectée — maladie fongique formant des pustules orangées.",
        "conseil": "Retirez les feuilles infectées. Appliquez un fongicide systémique."
    }
}

# ──────────────────────────────────────────────
#  TRANSFORMATION DES IMAGES
# ──────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],   # Normalisation standard ImageNet
        std=[0.229, 0.224, 0.225]
    )
])

# ──────────────────────────────────────────────
#  CHARGEMENT DU MODÈLE RESNET18
# ──────────────────────────────────────────────
model = None

def load_model():
    global model
    if not os.path.exists(MODEL_PATH):
        print(f"⚠️  Modèle introuvable : {MODEL_PATH}")
        print("    Place ton fichier .pth dans le même dossier que app.py")
        return

    try:
        # Créer l'architecture ResNet18
        model = models.resnet18(weights=None)

        # Adapter la dernière couche pour 3 classes
        model.fc = nn.Linear(512, NUM_CLASSES)

        # Charger les poids
        state_dict = torch.load(MODEL_PATH, map_location=torch.device('cpu'))
        model.load_state_dict(state_dict)

        # Mode évaluation (pas d'entraînement)
        model.eval()

        print(f"✅ Modèle ResNet18 chargé : {MODEL_PATH}")
        print(f"   Classes : {CLASS_NAMES}")

    except Exception as e:
        print(f"❌ Erreur chargement modèle : {e}")
        model = None

# ──────────────────────────────────────────────
#  PRÉDICTION
# ──────────────────────────────────────────────
def predict_image(image_bytes):
    """Prédit la maladie à partir des bytes d'une image."""
    # Charger et transformer l'image
    img    = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = transform(img).unsqueeze(0)   # (1, 3, H, W)

    # Prédiction sans gradient (plus rapide)
    with torch.no_grad():
        outputs = model(tensor)
        probas  = torch.softmax(outputs, dim=1)[0].numpy()

    idx    = int(np.argmax(probas))
    classe = CLASS_NAMES[idx]

    return {
        "classe"        : classe,
        "confiance"     : float(probas[idx]) * 100,
        "probabilites"  : {
            CLASS_NAMES[i]: float(probas[i]) * 100
            for i in range(NUM_CLASSES)
        },
        "info": CLASS_INFO[classe]
    }

# ──────────────────────────────────────────────
#  ROUTES FLASK
# ──────────────────────────────────────────────
@app.route("/")
def index():
    model_status = "chargé" if model else "introuvable"
    return render_template("index.html", model_status=model_status)

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Modèle non chargé. Vérifie MODEL_PATH dans app.py."}), 500

    if "image" not in request.files:
        return jsonify({"error": "Aucune image reçue."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Fichier vide."}), 400

    allowed = {".jpg", ".jpeg", ".png", ".bmp"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed:
        return jsonify({"error": f"Format non supporté. Utilise : JPG, PNG, BMP"}), 400

    try:
        image_bytes = file.read()

        # Encoder l'image en base64 pour l'afficher
        img_b64 = base64.b64encode(image_bytes).decode("utf-8")
        mime    = "image/jpeg" if ext in [".jpg", ".jpeg"] else "image/png"

        result = predict_image(image_bytes)
        result["image_b64"] = f"data:{mime};base64,{img_b64}"
        result["filename"]  = file.filename

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": f"Erreur : {str(e)}"}), 500

# ──────────────────────────────────────────────
#  LANCEMENT
# ──────────────────────────────────────────────
if __name__ == "__main__":
    load_model()
    print("\n🌿 SmartLeaf démarré !")
    print("   → Ouvre http://localhost:5005\n")
    app.run(host='0.0.0.0', port=5005, debug=False)
