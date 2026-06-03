import cv2
import numpy as np

def preprocess_image(image_path, target_size=(32, 32)):
    """Preprocess an image for OCR."""
    # Read image in grayscale
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # Resize and normalize
    image = cv2.resize(image, target_size)
    image = image.astype('float32') / 255.0
    
    # Invert colors (black text on white background)
    image = 1 - image
    
    # Add channel dimension (for CNN)
    image = np.expand_dims(image, axis=-1)
    
    return image

# Example usage
if __name__ == "__main__":
    image = preprocess_image("data/training_data/sample.png")
    print(f"Preprocessed image shape: {image.shape}")
    
