# 🌿 System Week Project — ENIT 2025

Two AI-powered mini-projects built during System Week at the National Engineering School of Tunis (ENIT).

---

## 📁 Project Structure

```
system-week/
│
├── part1-plant-disease/
│   ├── app.py                      # Flask web app for plant disease detection
│   ├── plant_model_trained.pth     # Trained ResNet18 model
│   └── templates/
│       └── index.html              # Frontend interface
│
├── part2-weather-prediction/
│   ├── prediction_lstm.py          # LSTM model for weather forecasting
│   ├── prediction_lstm_jeudi.csv   # Forecast results (Thursday 12h-14h)
│   └── prediction_lstm_jeudi.png  # Forecast visualization
│
└── README.md
```

---

## 🌿 Part 1 — Plant Disease Classification

A deep learning web application that classifies plant/paper leaf health status from an uploaded image.

### Classes
| Label | Description |
|-------|-------------|
| ✅ Healthy | Leaf is in good condition |
| 🍂 Powdery | Powdery mildew detected (fungal disease) |
| 🔴 Rust | Rust disease detected (fungal pustules) |

### Model
- Architecture: **ResNet18** (pretrained, fine-tuned)
- Input size: 64×64 RGB images
- Framework: **PyTorch**
- Output: Class label + confidence score + treatment advice

### Dataset
Kaggle — Plant Disease Classification:  
🔗 https://www.kaggle.com/code/vad13irt/plant-disease-classification/input

### Run the app
```bash
pip install flask torch torchvision pillow numpy
python app.py
```
Then open: [http://localhost:5005](http://localhost:5005)

---

## 🌦️ Part 2 — On-Campus Weather Prediction (LSTM)

An LSTM-based time series forecasting model trained on real temperature and humidity data collected inside ENIT over 2 days.

### What it does
- Collects sensor data (temperature & humidity) every 5 minutes
- Cleans and resamples the data
- Trains an LSTM neural network on the historical data
- Forecasts temperature and humidity for **Thursday 05/03/2026 12h–14h**

### Model
- Architecture: **LSTM** (64 hidden units, 1 layer)
- Framework: **PyTorch**
- Metrics: RMSE & MAE for both temperature and humidity

### Results
Forecast saved to `prediction_lstm_jeudi.csv` and visualized in `prediction_lstm_jeudi.png`

### Run
```bash
pip install pandas numpy matplotlib torch
python prediction_lstm.py
```

---

## 👩‍💻 Author
**Maram Hammami** — 1st Year IT Engineering Student, ENIT  
🔗 [GitHub](https://github.com/maramhammami-svg) | [LinkedIn](https://www.linkedin.com/in/maram-hammami-7589a8391)
