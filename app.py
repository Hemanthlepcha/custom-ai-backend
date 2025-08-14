from flask import Flask, request, jsonify, session
from flask_cors import CORS
import os
from werkzeug.utils import secure_filename
import PyPDF2
import docx
import pdfplumber
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import json
import uuid
from datetime import datetime
import re
import markdown

app = Flask(__name__)
CORS(app, supports_credentials=True)
app.secret_key = 'your-secret-key-change-this'

# Configuration
UPLOAD_FOLDER = 'uploads'
CHAT_HISTORY_FOLDER = 'chat_history'
ALLOWED_EXTENSIONS = {'pdf', 'docx', 'txt'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Ensure directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CHAT_HISTORY_FOLDER, exist_ok=True)

# Initialize AI models
print("Loading AI models...")
device = "cuda" if torch.cuda.is_available() else "cpu"

# Use Mistral or similar model for better responses
model_name = "microsoft/DialoGPT-large"  # Can be replaced with "mistralai/Mistral-7B-Instruct-v0.1"
tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

chat_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16 if device == "cuda" else torch.float32)
chat_model.to(device)

# For document embeddings
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Global storage
sessions = {}  # session_id -> {documents, faiss_index, chat_history}

def get_session_id():
    if 'session_id' not in session:
        session['session_id'] = str(uuid.uuid4())
    return session['session_id']

def init_session(session_id):
    if session_id not in sessions:
        sessions[session_id] = {
            'documents': [],
            'faiss_index': None,
            'chat_history': [],
            'document_embeddings': None
        }
    return sessions[session_id]

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text_from_pdf(file_path):
    text = ""
    try:
        # Try pdfplumber first (better text extraction)
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except:
        # Fallback to PyPDF2
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
    return text

def extract_text_from_docx(file_path):
    doc = docx.Document(file_path)
    text = ""
    for paragraph in doc.paragraphs:
        text += paragraph.text + "\n"
    return text

def extract_text_from_txt(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        return file.read()

def chunk_text(text, chunk_size=1000, overlap=200):
    """Split text into overlapping chunks"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def process_document(file_path, filename, session_data):
    # Extract text based on file type
    if filename.endswith('.pdf'):
        text = extract_text_from_pdf(file_path)
    elif filename.endswith('.docx'):
        text = extract_text_from_docx(file_path)
    elif filename.endswith('.txt'):
        text = extract_text_from_txt(file_path)
    else:
        return False
    
    # Split text into chunks
    chunks = chunk_text(text)
    
    # Add to documents with metadata
    for i, chunk in enumerate(chunks):
        if chunk.strip():
            session_data['documents'].append({
                'text': chunk,
                'filename': filename,
                'chunk_id': i,
                'upload_time': datetime.now().isoformat()
            })
    
    # Create embeddings and FAISS index
    if session_data['documents']:
        texts = [doc['text'] for doc in session_data['documents']]
        embeddings = embedding_model.encode(texts)
        
        # Create FAISS index
        dimension = embeddings.shape[1]
        session_data['faiss_index'] = faiss.IndexFlatL2(dimension)
        session_data['faiss_index'].add(embeddings.astype('float32'))
        session_data['document_embeddings'] = embeddings
    
    return True

def search_documents(query, session_data, top_k=5):
    if not session_data['documents'] or session_data['faiss_index'] is None:
        return []
    
    query_embedding = embedding_model.encode([query])
    distances, indices = session_data['faiss_index'].search(query_embedding.astype('float32'), top_k)
    
    results = []
    for i, idx in enumerate(indices[0]):
        if idx < len(session_data['documents']):
            results.append({
                'text': session_data['documents'][idx]['text'],
                'filename': session_data['documents'][idx]['filename'],
                'chunk_id': session_data['documents'][idx]['chunk_id'],
                'score': float(distances[0][i])
            })
    
    return results

def generate_response(message, context_docs=None, chat_history=None):
    """Generate AI response with context"""
    try:
        # Build prompt with context
        prompt = ""
        
        if context_docs:
            prompt += "Context from uploaded documents:\n"
            for doc in context_docs[:3]:  # Use top 3 most relevant
                prompt += f"From {doc['filename']}: {doc['text'][:500]}...\n\n"
        
        if chat_history:
            prompt += "Previous conversation:\n"
            for msg in chat_history[-4:]:  # Last 4 messages for context
                prompt += f"User: {msg['message']}\nAssistant: {msg['response']}\n"
        
        prompt += f"User: {message}\nAssistant:"
        
        # Tokenize with attention mask
        encoded = tokenizer(
            prompt, 
            return_tensors='pt', 
            max_length=1024, 
            truncation=True,
            padding=True,
            return_attention_mask=True
        )
        
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        
        with torch.no_grad():
            outputs = chat_model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=200,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1
            )
        
        response = tokenizer.decode(outputs[0][input_ids.shape[1]:], skip_special_tokens=True)
        
        # Clean up response
        response = response.strip()
        if not response:
            if context_docs:
                response = f"Based on the uploaded documents, I found relevant information. However, I need more specific details to provide a complete answer about: {message}"
            else:
                response = "I understand your question. Could you please provide more details so I can give you a better answer?"
        
        return response
        
    except Exception as e:
        print(f"Error generating response: {e}")
        return "I apologize, but I encountered an error while processing your request. Please try again."

def save_chat_history(session_id, chat_history):
    """Save chat history to file"""
    try:
        file_path = os.path.join(CHAT_HISTORY_FOLDER, f"{session_id}.json")
        with open(file_path, 'w') as f:
            json.dump(chat_history, f, indent=2)
    except Exception as e:
        print(f"Error saving chat history: {e}")

def load_chat_history(session_id):
    """Load chat history from file"""
    try:
        file_path = os.path.join(CHAT_HISTORY_FOLDER, f"{session_id}.json")
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                return json.load(f)
    except Exception as e:
        print(f"Error loading chat history: {e}")
    return []

@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        session_id = get_session_id()
        session_data = init_session(session_id)
        
        data = request.json
        message = data.get('message', '')
        
        if not message:
            return jsonify({'error': 'No message provided'}), 400
        
        # Load existing chat history
        if not session_data['chat_history']:
            session_data['chat_history'] = load_chat_history(session_id)
        
        # Search for relevant documents
        relevant_docs = search_documents(message, session_data)
        
        # Generate response
        response = generate_response(message, relevant_docs, session_data['chat_history'])
        
        # Create chat entry
        chat_entry = {
            'id': str(uuid.uuid4()),
            'message': message,
            'response': response,
            'timestamp': datetime.now().isoformat(),
            'has_context': len(relevant_docs) > 0,
            'sources': [{'filename': doc['filename'], 'chunk_id': doc['chunk_id']} for doc in relevant_docs[:3]]
        }
        
        # Add to chat history
        session_data['chat_history'].append(chat_entry)
        
        # Save chat history
        save_chat_history(session_id, session_data['chat_history'])
        
        return jsonify({
            'response': response,
            'chat_id': chat_entry['id'],
            'has_document_context': len(relevant_docs) > 0,
            'sources': chat_entry['sources'],
            'session_id': session_id
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/upload', methods=['POST'])
def upload_file():
    try:
        session_id = get_session_id()
        session_data = init_session(session_id)
        
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            # Add timestamp to avoid conflicts
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{timestamp}_{filename}"
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            
            # Process the document
            success = process_document(file_path, filename, session_data)
            
            if success:
                return jsonify({
                    'message': f'File {file.filename} uploaded and processed successfully',
                    'filename': filename,
                    'original_filename': file.filename,
                    'document_count': len(session_data['documents']),
                    'session_id': session_id
                })
            else:
                return jsonify({'error': 'Failed to process document'}), 500
        
        return jsonify({'error': 'Invalid file type. Supported: PDF, DOCX, TXT'}), 400
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/documents', methods=['GET'])
def get_documents():
    try:
        session_id = get_session_id()
        session_data = init_session(session_id)
        
        # Get unique files with metadata
        files_info = {}
        for doc in session_data['documents']:
            filename = doc['filename']
            if filename not in files_info:
                files_info[filename] = {
                    'filename': filename,
                    'upload_time': doc['upload_time'],
                    'chunk_count': 0
                }
            files_info[filename]['chunk_count'] += 1
        
        return jsonify({
            'files': list(files_info.values()),
            'total_chunks': len(session_data['documents']),
            'session_id': session_id
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/chat/history', methods=['GET'])
def get_chat_history():
    try:
        session_id = get_session_id()
        session_data = init_session(session_id)
        
        if not session_data['chat_history']:
            session_data['chat_history'] = load_chat_history(session_id)
        
        return jsonify({
            'chat_history': session_data['chat_history'],
            'session_id': session_id
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/chat/clear', methods=['POST'])
def clear_chat():
    try:
        session_id = get_session_id()
        session_data = init_session(session_id)
        
        session_data['chat_history'] = []
        save_chat_history(session_id, [])
        
        return jsonify({'message': 'Chat history cleared', 'session_id': session_id})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/summarize', methods=['POST'])
def summarize_document():
    try:
        session_id = get_session_id()
        session_data = init_session(session_id)
        
        data = request.json
        filename = data.get('filename')
        
        if not filename:
            return jsonify({'error': 'No filename provided'}), 400
        
        # Get all chunks for the specified document
        doc_chunks = [doc['text'] for doc in session_data['documents'] if doc['filename'] == filename]
        
        if not doc_chunks:
            return jsonify({'error': 'Document not found'}), 404
        
        # Combine chunks and create summary prompt
        full_text = ' '.join(doc_chunks)[:4000]  # Limit text length
        summary_prompt = f"Please provide a comprehensive summary of the following document:\n\n{full_text}\n\nSummary:"
        
        # Generate summary
        summary = generate_response("Summarize this document", None, None)
        
        return jsonify({
            'filename': filename,
            'summary': summary,
            'word_count': len(full_text.split())
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': True,
        'device': device,
        'model_name': model_name
    })

@app.route('/api/session/new', methods=['POST'])
def new_session():
    # Clear current session and create new one
    session.clear()
    session_id = get_session_id()
    init_session(session_id)
    
    return jsonify({
        'session_id': session_id,
        'message': 'New session created'
    })

if __name__ == '__main__':
    print("Starting Flask server...")
    print(f"Using device: {device}")
    print(f"Model: {model_name}")
    app.run(debug=True, host='0.0.0.0', port=5000)