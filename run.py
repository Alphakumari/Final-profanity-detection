import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from app import create_app

# This line is critical — exposes 'app' at module level for Gunicorn
app = create_app()

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"\n  ProfanityGuard running on port {port}\n")
    app.run(debug=False, host='0.0.0.0', port=port)
