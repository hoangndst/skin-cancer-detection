import os
import yaml
import numpy as np
from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import io

app = Flask(__name__)

# Config
MODELS_DIR = 'models'
CONFIG_FILE = 'config.yaml'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

loaded_models = {}
models_config = []

def load_config():
    global models_config
    try:
        with open(CONFIG_FILE, 'r') as f:
            config = yaml.safe_load(f)
            models_config = config.get('models', [])
    except Exception as e:
        print(f"Error loading config: {e}")

def load_model_by_id(model_id):
    global loaded_models
    if model_id in loaded_models:
        return loaded_models[model_id]
    
    # Find model config
    model_info = next((m for m in models_config if m['id'] == model_id), None)
    if not model_info:
        print(f"Model ID {model_id} not found in config.")
        return None

    model_path = os.path.join(MODELS_DIR, model_info['filename'])
    print(f"Loading model {model_id} from {model_path}...")
    try:
        model = load_model(model_path, compile=False)
        loaded_models[model_id] = model
        print(f"Model {model_id} loaded successfully.")
        return model
    except Exception as e:
        print(f"Error loading model {model_id}: {e}")
        return None

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(img_bytes):
    # Resize to 224x224 as expected by ResNet50
    img = Image.open(io.BytesIO(img_bytes))
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize((224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = x / 255.0
    return x

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/models', methods=['GET'])
def get_models():
    return jsonify(models_config)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    model_id = request.form.get('model_id')

    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if not model_id:
        # Default to first model if not specified
        if models_config:
            model_id = models_config[0]['id']
        else:
             return jsonify({'error': 'No models available'}), 500

    if file and allowed_file(file.filename):
        try:
            model = load_model_by_id(model_id)
            if model is None:
                 return jsonify({'error': f'Model {model_id} not available'}), 500

            img_bytes = file.read()
            processed_img = preprocess_image(img_bytes)
            
            # Predict
            preds = model.predict(processed_img)
            
            result = {}
            if preds.shape[1] == 1:
                score = float(preds[0][0])
                
                if score < 0.3:
                    label = "Benign"
                elif score < 0.5:
                    label = "Likely Benign"
                elif score < 0.7:
                    label = "Uncertain"
                else:
                    label = "Needs Review"
                    
                confidence = score if score > 0.5 else 1 - score
                result = {
                    'label': label,
                    'confidence': f"{confidence:.2%}",
                    'raw_score': score
                }
            else:
                # Multi-class
                class_idx = np.argmax(preds[0])
                score = float(preds[0][class_idx])
                # Placeholder class names - user might need to update this
                class_names = ['Low Concern', 'High Concern'] 
                label = class_names[class_idx] if class_idx < len(class_names) else f"Class {class_idx}"
                result = {
                    'label': label,
                    'confidence': f"{score:.2%}"
                }

            return jsonify(result)
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

# Initialize on import
load_config()
# Preload the first model if available
if models_config:
    load_model_by_id(models_config[0]['id'])

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
