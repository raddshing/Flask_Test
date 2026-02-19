from app import app
import logging

# 로깅 설정
logging.basicConfig(level=logging.DEBUG)

if __name__ == "__main__":
    try:
        print("Starting Flask server...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    except Exception as e:
        print(f"Error occurred: {str(e)}")
        logging.exception("Failed to start server")