import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk, ImageOps
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("mnist_cnn_model.keras")

def predict_digit():
    file_path = filedialog.askopenfilename()
    if not file_path:
        return

    img = Image.open(file_path).convert("L")  # grayscale
    img_resized = ImageOps.pad(img, (28,28), color=0)  # maintain aspect ratio
    img_array = np.array(img_resized)/255.0
    img_array = img_array.reshape(1,28,28,1)

    pred = model.predict(img_array)
    pred_label = np.argmax(pred, axis=1)[0]

    img_preview = img.resize((150,150))
    img_tk = ImageTk.PhotoImage(img_preview)
    image_label.config(image=img_tk)
    image_label.image = img_tk

    result_label.config(text=f"Predicted Digit: {pred_label}")

root = tk.Tk()
root.title("MNIST Digit Recognizer")
root.geometry("300x400")
root.resizable(False, False)

btn_upload = tk.Button(root, text="Upload Image", command=predict_digit, width=20, height=2)
btn_upload.pack(pady=10)

image_label = tk.Label(root)
image_label.pack(pady=10)

result_label = tk.Label(root, text="Predicted Digit: None", font=("Helvetica", 16))
result_label.pack(pady=10)

root.mainloop()
