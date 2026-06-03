import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import json
import os
import datetime

# Load the trained model
model = tf.keras.models.load_model('models/ocr_model.h5')

# Load test data
(_, _), (test_images, test_labels) = mnist.load_data()
test_images = test_images.reshape((10000, 28, 28, 1)).astype('float32') / 255.0

# Predict classes for test images
predictions = model.predict(test_images)
predicted_classes = np.argmax(predictions, axis=1)

# Generate confusion matrix (Needs integer labels, so we do this BEFORE one-hot encoding)
cm = confusion_matrix(test_labels, predicted_classes)

# One-hot encode the test labels so they match the model's categorical_crossentropy loss
test_labels_encoded = to_categorical(test_labels, num_classes=10)

# Plot confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=range(10))
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix for OCR Model')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')

# Save the confusion matrix plot
os.makedirs("results", exist_ok=True)
plt.savefig("results/confusion_matrix.png")
plt.close()

# Evaluate the model (Using the one-hot encoded labels now)
test_loss, test_acc = model.evaluate(test_images, test_labels_encoded, verbose=2)
print(f"Test accuracy: {test_acc:.4f}")

# Store results in a JSON file
results = {
    "test_loss": float(test_loss),
    "test_accuracy": float(test_acc),
    "model_path": "models/ocr_model.h5",
    "dataset": "MNIST",
    "timestamp": str(datetime.datetime.now()),
    "confusion_matrix_image": "results/confusion_matrix.png"
}

# Save results to a JSON file
with open("results/evaluation_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("Results and confusion matrix saved to the 'results/' directory.")