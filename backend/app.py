from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import io
import cv2

app = Flask(__name__)
CORS(app)

model = load_model("digit_classifier_cnn.h5")

# Track prediction statistics
stats = {
    "total_predictions": 0,
    "predictions_by_digit": {str(i): 0 for i in range(10)}
}

def preprocess_mnist(img):
    # Convert to numpy
    img = np.array(img)

    # Apply Gaussian blur to smooth edges (reduce noise)
    img = cv2.GaussianBlur(img, (3, 3), 0)

    # Apply threshold to clean up the image
    _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    # Find bounding box of the digit
    coords = cv2.findNonZero(img)
    if coords is None:
        # No digit found, return empty image
        empty = np.zeros((28, 28), dtype=np.float32)
        return empty.reshape(1, 28, 28, 1)
    
    x, y, w, h = cv2.boundingRect(coords)
    cropped = img[y:y+h, x:x+w]

    # Calculate center of mass for better centering
    M = cv2.moments(cropped)
    if M['m00'] != 0:
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
    else:
        cx, cy = w // 2, h // 2

    # Determine the size to fit in 20x20 while preserving aspect ratio
    scale = min(20.0 / w, 20.0 / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # Resize the cropped digit
    if new_w > 0 and new_h > 0:
        resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        resized = cropped

    # Create 28x28 canvas and center the resized digit
    padded = np.zeros((28, 28), dtype=np.uint8)
    
    # Calculate position to center the digit
    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2
    
    # Place the digit on the canvas
    padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

    # Normalize to [0, 1]
    padded = padded.astype(np.float32) / 255.0

    return padded.reshape(1, 28, 28, 1)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        file = request.files["image"]
        img = Image.open(io.BytesIO(file.read())).convert("L")

        processed = preprocess_mnist(img)

        prediction = model.predict(processed, verbose=0)
        digit = int(np.argmax(prediction))
        confidence = float(np.max(prediction))
        
        # Update statistics
        stats["total_predictions"] += 1
        stats["predictions_by_digit"][str(digit)] += 1
        
        # Get all probabilities for debugging
        all_probs = prediction[0].tolist()
        
        # Optional: Convert preprocessed image to base64 for debugging
        preprocessed_img = (processed[0, :, :, 0] * 255).astype(np.uint8)
        _, buffer = cv2.imencode('.png', preprocessed_img)
        import base64
        preprocessed_base64 = base64.b64encode(buffer).decode('utf-8')

        return jsonify({
            "digit": digit,
            "confidence": round(confidence * 100, 2),
            "probabilities": [round(p * 100, 2) for p in all_probs],
            "preprocessed": preprocessed_base64
        })

    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route("/stats", methods=["GET"])
def get_stats():
    """Get prediction statistics"""
    return jsonify(stats)

@app.route("/model-info", methods=["GET"])
def model_info():
    """Get model information"""
    try:
        return jsonify({
            "name": "MNIST CNN Classifier",
            "input_shape": [28, 28, 1],
            "output_classes": 10,
            "framework": "TensorFlow/Keras",
            "model_type": "Convolutional Neural Network"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/reset-stats", methods=["POST"])
def reset_stats():
    """Reset prediction statistics"""
    global stats
    stats["total_predictions"] = 0
    stats["predictions_by_digit"] = {str(i): 0 for i in range(10)}
    return jsonify({"message": "Statistics reset successfully"})

if __name__ == "__main__":
    app.run(debug=True)
