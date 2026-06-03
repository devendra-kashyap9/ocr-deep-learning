import cv2
import os
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from preprocessing import preprocess_image

# Load the trained model
model = tf.keras.models.load_model('models/ocr_model.h5')

# Load and preprocess a custom image
image = preprocess_image("data/testing_data/sample.png", target_size=(28, 28))
image = np.expand_dims(image, axis=0)  # Add batch dimension

# Predict the character
prediction = model.predict(image)
predicted_class = np.argmax(prediction, axis=1)[0]
print(f"Predicted class: {predicted_class}")
print(prediction)

# --- Visualize the input image and prediction ---
# Remove batch dimension and rescale for visualization
input_image = image[0]  # Shape: (28, 28, 1 or 3)

# If grayscale (1 channel), squeeze to (28, 28)
if input_image.shape[-1] == 1:
    input_image = np.squeeze(input_image, axis=-1)

# Rescale from [0, 1] to [0, 255] if normalized
input_image = (input_image * 255).astype(np.uint8)

# Display the input image
plt.figure(figsize=(8, 4))

# Input image
plt.subplot(1, 2, 1)
plt.imshow(input_image, cmap='gray')
plt.title("Input Image")
plt.axis('off')

# Prediction probabilities (as a bar chart)
plt.subplot(1, 2, 2)
plt.bar(range(len(prediction[0])), prediction[0])
plt.title(f"Predicted Class: {predicted_class}")
plt.xlabel("Class Index")
plt.ylabel("Probability")

plt.tight_layout()

# Save the visual result to a file instead of trying to open a window
os.makedirs("results", exist_ok=True)
plt.savefig("results/custom_prediction.png")
plt.close()

print("Visualization saved to 'results/custom_prediction.png'")