import nltk
import os

def download_nltk_data():
    nltk_data_dir = os.path.join(os.path.dirname(__file__), 'nltk_data')
    os.makedirs(nltk_data_dir, exist_ok=True)
    nltk.data.path.insert(0, nltk_data_dir)

    packages = [
        'punkt', 'punkt_tab', 'stopwords',
        'wordnet', 'averaged_perceptron_tagger'
    ]
    for pkg in packages:
        try:
            nltk.download(pkg, download_dir=nltk_data_dir, quiet=True)
        except Exception as e:
            print(f"NLTK download warning ({pkg}): {e}")

if __name__ == '__main__':
    download_nltk_data()
    print("NLTK data downloaded successfully.")
