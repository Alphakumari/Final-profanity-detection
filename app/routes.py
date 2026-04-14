# app/routes.py
import os
import sys

# Allow importing from src/
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..')))

from flask import Blueprint, request, jsonify, render_template
from src.predict import ProfanityDetector

main = Blueprint('main', __name__)

# Load model once at startup
_detector = None

def get_detector():
    global _detector
    if _detector is None:
        base = os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', 'artifacts'))
        _detector = ProfanityDetector(
            model_path     = os.path.join(base, 'best_model.keras'),
            tokenizer_path = os.path.join(base, 'tokenizer.pkl'),
            config_path    = os.path.join(base, 'model_config.json')
        )
        print("Model loaded successfully.")
    return _detector


@main.route('/')
def index():
    return render_template('index.html')


@main.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(silent=True)
    if not data or 'text' not in data or not data['text'].strip():
        return jsonify({'error': 'Please provide a non-empty text field.'}), 400
    try:
        result = get_detector().predict(data['text'])
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@main.route('/predict_batch', methods=['POST'])
def predict_batch():
    data = request.get_json(silent=True)
    if not data or 'texts' not in data or not isinstance(data['texts'], list):
        return jsonify({'error': 'Provide a JSON body: {"texts": [...]}'}), 400
    try:
        results = get_detector().predict_batch(data['texts'])
        return jsonify({'results': results, 'count': len(results)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@main.route('/health')
def health():
    return jsonify({'status': 'ok', 'model': 'ProfanityDetector_BiLSTM'})