
from flask import Flask, render_template, request
import importlib, os, json, pandas as pd
from PIL import Image
import io

app = Flask(__name__)
BASE_DIR = os.path.dirname(__file__)
LABELS_PATH = os.path.join(BASE_DIR, 'model', 'labels.json')
NUTRITION_CSV = os.path.join(BASE_DIR, 'nutrition.csv')
with open(LABELS_PATH,'r') as f:
    labels = json.load(f)
nutrition_df = pd.read_csv(NUTRITION_CSV)

# Try to load tensorflow model if available
tf = None
model = None
try:
    import tensorflow as tf
    model = tf.keras.models.load_model(os.path.join(BASE_DIR,'model','food_model_full.h5'))
    use_tf = True
except Exception as e:
    use_tf = False
    # fallback to heuristic stub
    stub = importlib.import_module('model.model_stub')

def prepare_image(stream, target_size=(128,128)):
    img = Image.open(stream).convert('RGB').resize(target_size)
    return img

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded", 400
    file = request.files['file']
    img = prepare_image(file)
    if use_tf and model is not None:
        import numpy as np
        arr = np.array(img)/255.0
        preds = model.predict(np.expand_dims(arr,0))
        idx = int(preds[0].argmax())
    else:
        idx = stub.predict_from_image(img)
    food = labels.get(str(idx),'unknown')
    nutrition = nutrition_df[nutrition_df['Food']==food].to_dict(orient='records')
    nutrition = nutrition[0] if len(nutrition)>0 else None
    return render_template('result.html', food=food, nutrition=nutrition)

if __name__ == '__main__':
    app.run(debug=True)
