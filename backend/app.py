from flask import Flask, request, jsonify
from flask_cors import CORS
import logging
from logging.handlers import RotatingFileHandler
import os

from services.prediction_service import predict_review
from utils.highlight_words import find_suspicious_words


def create_app() -> Flask:
    app = Flask(__name__)
    CORS(app)

    os.makedirs("logs", exist_ok=True)

    handler = RotatingFileHandler("logs/app.log", maxBytes=1_000_000, backupCount=3)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s - %(message)s")
    handler.setFormatter(formatter)
    logging.basicConfig(level=logging.INFO, handlers=[handler, logging.StreamHandler()])

    @app.route("/health", methods=["GET"])
    def health() -> tuple:
        return jsonify({"status": "ok"}), 200

    @app.route("/predict", methods=["POST"])
    def predict() -> tuple:
        data = request.get_json(silent=True) or {}
        review = data.get("review", "")

        if not isinstance(review, str) or not review.strip():
            return jsonify({"error": "Field 'review' is required and must be a non-empty string."}), 400

        try:
            result = predict_review(review)
            return jsonify(result), 200
        except Exception as exc:  # noqa: BLE001
            logging.exception("Prediction failed")
            return jsonify({"error": "Prediction failed", "details": str(exc)}), 500

    @app.route("/highlight", methods=["POST"])
    def highlight() -> tuple:
        data = request.get_json(silent=True) or {}
        review = data.get("review", "")

        if not isinstance(review, str) or not review.strip():
            return jsonify({"error": "Field 'review' is required and must be a non-empty string."}), 400

        suspicious = find_suspicious_words(review)
        return jsonify({"suspicious_words": suspicious}), 200

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
