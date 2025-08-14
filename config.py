import os

class Config:
    # Model Configuration
    MODEL_NAME = os.getenv('MODEL_NAME', 'microsoft/DialoGPT-large')
    # Alternative models you can use:
    # MODEL_NAME = 'mistralai/Mistral-7B-Instruct-v0.1'
    # MODEL_NAME = 'microsoft/DialoGPT-medium'  # Smaller, faster
    # MODEL_NAME = 'facebook/blenderbot-400M-distill'
    
    # Embedding Model
    EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2')
    
    # File Configuration
    MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB
    ALLOWED_EXTENSIONS = {'pdf', 'docx', 'txt'}
    UPLOAD_FOLDER = 'uploads'
    CHAT_HISTORY_FOLDER = 'chat_history'
    
    # Text Processing
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    MAX_CONTEXT_DOCS = 5
    
    # Generation Parameters
    MAX_NEW_TOKENS = 200
    TEMPERATURE = 0.7
    REPETITION_PENALTY = 1.1
    
    # API Configuration
    CORS_ORIGINS = ['http://localhost:3000', 'http://127.0.0.1:3000']
    
    # Hugging Face API (optional)
    HF_API_TOKEN = os.getenv('HF_API_TOKEN')
    USE_HF_API = os.getenv('USE_HF_API', 'false').lower() == 'true'