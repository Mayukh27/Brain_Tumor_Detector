import os
import flask
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import numpy as np
from io import BytesIO

UPLOAD_FOLDER = os.path.join('static', 'photos')
app = flask.Flask(__name__, template_folder='templates')
app.secret_key = "secret key"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

ALLOWED_EXTENSIONS = set(['png', 'jpg', 'jpeg', 'gif'])

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

LABELS = ['None', 'Meningioma', 'Glioma', 'Pituitary']

# Load the TensorFlow model
model = load_model('./models/bt_resnet50_model.keras')

def preprocess_image(image_bytes):
    image = Image.open(BytesIO(image_bytes))
    image = image.convert('RGB')
    image = image.resize((64, 64))
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = image / 255.0
    return image

def get_prediction(image_bytes):
    image = preprocess_image(image_bytes)
    predictions = model.predict(image)
    predicted_class = LABELS[np.argmax(predictions)]
    return predicted_class

@app.route('/')
def main():
    return render_template('index.html')

@app.route('/upload_image', methods=['POST'])
def upload_image():
    if 'file' not in request.files:
        return redirect(url_for('main'))
    
    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('main'))
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        with open(filepath, 'rb') as f:
            image_bytes = f.read()
        
        result = get_prediction(image_bytes)
        
        return render_template('result.html', result=result)
    else:
        return redirect(url_for('error', message='File type not allowed'))

@app.route('/error')
def error():
    message = request.args.get('message', 'An error occurred')
    return render_template('error.html', message=message)

if __name__ == '__main__':
    app.run(debug=True)