import joblib
import numpy as np
import pandas as pd
import torch
import tensorflow as tf
from flask import Flask, render_template, request

from models.MLP_Numpy import MLP_Numpy
from models.CNN_Numpy import CNN_Numpy
from models.CNN_Pytorch import CNN_PyTorch

app = Flask(__name__)

ORDINAL_MAP = {
    "Low": 0, "Moderate": 1, "High": 2,
    "Poor": 0, "Average": 1, "Healthy": 2, "Good": 2,
    "Never": 0, "Occasionally": 1, "Frequently": 2,
    "No": 0, "Yes": 1,
    "Rural": 0, "Urban": 1,
}

LABEL_INFO = {
    0: {"text": "Nguy cơ thấp (Low)", "color": "#16a34a"},
    1: {"text": "Nguy cơ trung bình (Moderate)", "color": "#d97706"},
    2: {"text": "Nguy cơ cao (High)", "color": "#dc2626"},
}

# 1. Load preprocessor & metadata từ features.joblib
features_data = joblib.load("features.joblib")
preprocessor = features_data["preprocessor"]
encode_category, ordinal_category, numeric_category = features_data["category"]
n_features = features_data["x"][0].shape[1]

# 2. Load 4 models (nạp thẳng vào class có sẵn)
mlp_data = joblib.load("models/mlp_weights.joblib")
mlp_numpy = MLP_Numpy(layer_sizes=tuple(mlp_data["layer_sizes"]))
mlp_numpy.weights = mlp_data["weights"]
mlp_numpy.biases = mlp_data["biases"]

cnn_data = joblib.load("models/cnn_weights.joblib")
cnn_numpy = CNN_Numpy(input_length=n_features, input_channels=1, num_classes=3)
cnn_numpy.K1, cnn_numpy.b1 = cnn_data["K1"], cnn_data["b1"]
cnn_numpy.K2, cnn_numpy.b2 = cnn_data["K2"], cnn_data["b2"]
cnn_numpy.W3, cnn_numpy.b3 = cnn_data["W3"], cnn_data["b3"]
cnn_numpy.W4, cnn_numpy.b4 = cnn_data["W4"], cnn_data["b4"]

cnn_pytorch = CNN_PyTorch(n_features)
cnn_pytorch.load_state_dict(torch.load("models/cnn_pytorch.pt", map_location="cpu", weights_only=True))
cnn_pytorch.eval()

cnn_tf = tf.keras.models.load_model("models/cnn_tensorflow.keras")


@app.route("/")
def index():
    return render_template(
        "index.html",
        numeric_category=numeric_category,
        ordinal_category=ordinal_category,
        encode_category=encode_category,
    )


@app.route("/result", methods=["POST"])
def result():
    raw_row, form_display = {}, {}

    for col in numeric_category:
        val = float(request.form.get(col, 0))
        raw_row[col] = form_display[col] = val

    for col in ordinal_category:
        text_val = request.form.get(col, "No")
        raw_row[col] = ORDINAL_MAP.get(text_val, 0)
        form_display[col] = text_val

    for col in encode_category:
        text_val = request.form.get(col, "")
        raw_row[col] = form_display[col] = text_val

    X_scaled = preprocessor.transform(pd.DataFrame([raw_row]))

    # Dự đoán bằng 4 model đã nạp
    with torch.no_grad():
        prob_pt = torch.softmax(
            cnn_pytorch(torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(1)),
            dim=1
        ).numpy()[0]

    model_outputs = [
        ("MLP NumPy (Chính)", mlp_numpy.predict_proba(X_scaled)[0]),
        ("CNN PyTorch", prob_pt),
        ("CNN TensorFlow", cnn_tf.predict(X_scaled.astype(np.float32).reshape(-1, n_features, 1), verbose=0)[0]),
        ("CNN NumPy", cnn_numpy.predict_proba(X_scaled.astype(np.float32)[:, :, np.newaxis])[0]),
    ]

    results = []
    for name, probs in model_outputs:
        pred_cls = int(np.argmax(probs))
        results.append({
            "model": name,
            "pred_class": pred_cls,
            "label": LABEL_INFO[pred_cls]["text"],
            "color": LABEL_INFO[pred_cls]["color"],
            "confidence": round(float(probs[pred_cls]) * 100, 2),
            "probs": {
                "Low": round(float(probs[0]) * 100, 2),
                "Moderate": round(float(probs[1]) * 100, 2),
                "High": round(float(probs[2]) * 100, 2),
            },
        })

    return render_template("result.html", results=results, primary=results[0], form_data=form_display)


if __name__ == "__main__":
    app.run(debug=True)
