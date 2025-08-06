import os

class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "default_secret_key")
    MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
    MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
