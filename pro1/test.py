import numpy as np, os, json
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# === CONFIG ===
model = load_model('sign_language_model_1.h5')
IMG_SIZE = model.input_shape[1]
CONFIDENCE = 0.10

# === Load label map ===
try:
    with open("labels.json") as f:
        label_map = json.load(f)
except FileNotFoundError:
    classes = sorted(os.listdir("dataset"))
    label_map = {cls: i for i, cls in enumerate(classes)}

labels = {v: k for k, v in label_map.items()}

# === Define list of test image paths (CORRECTLY formatted) ===
test_image_paths = [
    "test_dataset/2.jpg",
    "test_dataset/4.jpg",
    "test_dataset/6.jpg",
    "C:\\Users\\ayush\\OneDrive\\Desktop\\pro1\\test_dataset\\image.png",
    "test_dataset/Screenshot 2025-07-26 130512.png"
]

# === Predict each image ===
for path in test_image_paths:
    try:
        img = image.load_img(path, target_size=(IMG_SIZE, IMG_SIZE))
        x = np.expand_dims(image.img_to_array(img) / 255.0, axis=0)
        pred = model.predict(x, verbose=0)
        idx = np.argmax(pred)
        conf = np.max(pred)

        if conf > CONFIDENCE:
            print(f"✅ {os.path.basename(path)} → {labels[idx]} ({conf*100:.2f}%)")
        else:
            print(f"⚠️ {os.path.basename(path)} → Low confidence ({conf*100:.2f}%) — guessed: {labels[idx]}")
    except Exception as e:
        print(f"❌ {path} → {e}")

print("\n🔍 Done.")
