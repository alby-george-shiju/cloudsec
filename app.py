from flask import Flask, render_template, request, redirect, url_for, session, flash
import numpy as np
import tensorflow as tf
import pickle
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = 'your_secret_key_here' # Required for sessions and flashing messages

# --- Database Setup ---
def init_db():
    conn = sqlite3.connect('users.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# --- Model Loading ---
model = tf.keras.models.load_model('incident_model.h5')
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# --- Routes ---

@app.route('/')
def home():
    # This is the new starting entry point
    return render_template('home.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = generate_password_hash(request.form['password'])
        
        try:
            conn = sqlite3.connect('users.db')
            cursor = conn.cursor()
            cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, password))
            conn.commit()
            conn.close()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username already exists.', 'danger')
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password_candidate = request.form['password']
        
        conn = sqlite3.connect('users.db')
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
        user = cursor.fetchone()
        conn.close()

        if user and check_password_hash(user[2], password_candidate):
            session['logged_in'] = True
            session['username'] = username
            return redirect(url_for('index'))
        else:
            flash('Invalid login credentials', 'danger')
            
    return render_template('login.html')

@app.route('/index')
def index():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
        
    input_data = [float(request.form.get(f'x{i}')) for i in range(1, 16)]
    features_scaled = scaler.transform([input_data])
    features_reshaped = features_scaled.reshape((1, 1, 15))
    
    prediction = model.predict(features_reshaped)[0][0]
    result_text = "Malicious (Hack)" if prediction > 0.5 else "Safe (No Hack)"
    confidence = round(float(prediction if prediction > 0.5 else 1 - prediction) * 100, 2)

    return render_template('result.html', prediction=result_text, confidence=confidence)

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('home'))

if __name__ == '__main__':
    app.run(debug=True)