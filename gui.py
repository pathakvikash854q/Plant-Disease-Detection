import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load trained model
model = load_model("plant_disease_model.h5")

# Class names
import os

class_names = [
    
    "Pepper_bell_Bacterial_spot",
    "Pepper_bell_healthy",
    "Potato_Early_blight",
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
    
def upload_image():
    global selected_image

    file_path = filedialog.askopenfilename(
        title="Select Plant Image",
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png")
        ]
    )

    if not file_path:
        return

    selected_image = file_path

    img = Image.open(file_path)
    img.thumbnail((350, 200))

    photo = ImageTk.PhotoImage(img)

    image_label.config(
        image=photo,
        text=""
    )
    image_label.image = photo

    result_label.config(
        text="Image selected. Click Predict Disease.",
        fg="#333333"
    )


def predict_disease():
    global advice

    if selected_image is None:
        messagebox.showwarning(
            "Warning",
            "Please upload a plant image first."
        )
        return

    img = image.load_img(
        selected_image,
        target_size=(128, 128)
    )

    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    prediction = model.predict(
        img_array,
        verbose=0
    )

    predicted_class = np.argmax(prediction[0])
    confidence = np.max(prediction[0]) * 100

    disease = class_names[predicted_class]

    if "healthy" in disease.lower():
        status = "Status: Healthy 🌿"

        advice = (
            "Advice:\n"
            "The plant appears healthy. Continue regular watering, "
            "provide adequate sunlight, and monitor the plant regularly "
            "for any signs of disease."
        )

        status_color = "#2E7D32"

    else:
        status = "Status: Disease Detected ⚠️"

        advice = (
            "Advice:\n"
            "The plant may be affected by a disease. Remove severely "
            "affected leaves, maintain proper watering and sunlight, "
            "keep the plant area clean, and monitor the plant regularly. "
            "For proper treatment, consult an agriculture expert."
        )

        status_color = "#C62828"

    result_label.config(
    text=f"Disease: {disease}\n"
         f"Confidence: {confidence:.2f}%\n\n"
         f"{status}",
    fg=status_color
)
    
  

def reset():
    global selected_image
    selected_image = None
    advice= "please upload and predict a plant image first."
    image_label.config(image="")
    result_label.config(text="Upload a plant image to start.")

def show_advice():
     if selected_image is None:
        messagebox.showwarning(
            "Warning",
            "Please upload and predict a plant image first."
        )
        return

     advice_window = tk.Toplevel(root)
     advice_window.title("Plant Care Advice")
     advice_window.geometry("500x300")
     advice_window.configure(bg="#EAF4EA")

     tk.Label(
        advice_window,
        text="🌿 Plant Care Advice",
        font=("Arial", 18, "bold"),
        bg="#EAF4EA",
        fg="#1B5E20"
    ).pack(pady=15)

     tk.Label(
        advice_window,
        text=advice,
        font=("Arial", 12),
        bg="#EAF4EA",
        wraplength=430,
        justify="center"
    ).pack(pady=20)   
        


# GUI window
root = tk.Tk()
root.title("Plant Disease Detection System")
root.geometry("650x750")
root.resizable(False, False)
root.configure(bg="#EAF4EA")

# Main heading
title = tk.Label(
    root,
    text="🌱 Plant Disease Detection",
    font=("Arial", 24, "bold"),
    bg="#EAF4EA",
    fg="#1B5E20"
)
subtitle = tk.Label(
    root,
    text="AI-based plant health analysis",
    font=("Arial", 12),
    bg="#EAF4EA",
    fg="#555555"
)
title.pack(pady=(20, 5))
subtitle.pack(pady=(0, 10))

# Image display area
image_frame = tk.Frame(
    root,
    width=500,
    height=220,
    relief="groove",
    bd=2
)
image_frame.pack(pady=10)
image_frame.pack_propagate(False)

image_label = tk.Label(
    image_frame,
    text="No plant image selected",
    font=("Arial", 13)
)
image_label.pack(expand=True)

# Upload button
upload_button = tk.Button(
    root,
    text="📁  Upload Plant Image",
    command=upload_image,
    font=("Arial", 14, "bold"),
    width=25,
    height=2
)
upload_button.pack(pady=8)

# Predict button
predict_button = tk.Button(
    root,
    text="🔍  Predict Disease",
    command=predict_disease,
    font=("Arial", 14, "bold"),
    width=25,
    height=2
)
predict_button.pack(pady=8)

advice_button = tk.Button(
    root,
    text="🌿 Plant Care Advice",
    command=show_advice,
    font=("Arial", 13, "bold"),
    width=25,
    height=2
)
advice_button.pack(pady=8)

# Result box
result_frame = tk.Frame(
    root,
    bg="white",
    relief="groove",
    bd=2,
    width=540,
    height=130
)

result_frame.pack(pady=15)
result_frame.pack_propagate(False)

result_label = tk.Label(
    result_frame,
    text="Upload a plant image to start.",
    font=("Arial", 12),
    bg="white",
    fg="#333333",
    justify="center"
)
result_label.pack(expand=True)

def show_advice():
    if selected_image is None:
        messagebox.showwarning(
            "Warning",
            "Please upload and predict a plant image first."
        )
        return

    advice_window = tk.Toplevel(root)
    advice_window.title("Plant Care Advice")
    advice_window.geometry("500x300")
    advice_window.configure(bg="#EAF4EA")

    tk.Label(
        advice_window,
        text="🌿 Plant Care Advice",
        font=("Arial", 18, "bold"),
        bg="#EAF4EA",
        fg="#1B5E20"
    ).pack(pady=15)

    tk.Label(
        advice_window,
        text=advice,
        font=("Arial", 12),
        bg="#EAF4EA",
        wraplength=430,
        justify="center"
    ).pack(pady=20)


# Reset Button
reset_button = tk.Button(
    root,
    text="↻ Reset",
    command=reset,
    font=("Arial", 12),
    width=15,
    height=1
)

reset_button.pack(pady=5)


# Footer
footer = tk.Label(
    root,
    text="Plant Disease Detection System • AI Project",
    font=("Arial", 9)
)

footer.pack(side="bottom", pady=5)

root.mainloop()