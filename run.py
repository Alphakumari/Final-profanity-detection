# run.py  ← run this file to start the web app
import os
import sys

# Make sure src/ is importable
sys.path.insert(0, os.path.dirname(__file__))

from app import create_app

if __name__ == '__main__':
    app = create_app()
    print("\n" + "=" * 50)
    print("  ProfanityGuard Web App")
    print("  URL: http://127.0.0.1:5000")
    print("=" * 50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)