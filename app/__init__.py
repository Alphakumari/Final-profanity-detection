import os
import sys

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..')))

from flask import Flask


def create_app():
    # Download NLTK data safely
    try:
        from nltk_setup import download_nltk_data
        download_nltk_data()
    except Exception as e:
        print(f"NLTK setup warning: {e}")

    app = Flask(__name__,
                template_folder='templates',
                static_folder='static')
    app.config['JSON_SORT_KEYS'] = False

    from .routes import main
    app.register_blueprint(main)

    return app
