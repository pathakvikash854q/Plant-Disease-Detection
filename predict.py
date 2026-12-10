import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# Load trained model
model = tf.keras.models.load_model("plant_disease_model.h5")

# Class names — same order as training folders
class_names = [
    "Pepper_bell_Bacterial_spot",
    "Pepper_bell_healthy",
    "Potato_Early_blight",
    "Potato_healthy",
    "Potato_Late_blight",
    "Tomato_Target_Spot",
    "Tomato_Tomato_mosaic_virus",
    "Tomato_Tomato_YellowLeaf_Curl_Virus",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite"
]

# Image to predict
image_path = "dataset/test_image.jpg"

# Check image exists
if not os.path.exists(image_path):
    print("❌ Image not found:", image_path)
    print("Please put a plant image inside the dataset folder.")
    exit()

# Load and prepare image
img = image.load_img(image_path, target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# Prediction
prediction = model.predict(img_array)
predicted_class = np.argmax(prediction[0])
confidence = np.max(prediction[0]) * 100

print("\n🌱 Plant Disease Detection Result")
print("--------------------------------")
print("Disease:", class_names[predicted_class])
print("Confidence:", round(confidence, 2), "%")