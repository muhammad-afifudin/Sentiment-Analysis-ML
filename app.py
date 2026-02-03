from flask import Flask, request, render_template, session, redirect, url_for, jsonify
from transformers import pipeline
import nltk
import sqlite3
from flask_cors import CORS
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
import pandas as pd

# Download stopwords
nltk.download('stopwords')
from nltk.corpus import stopwords

# Initialize Flask
app = Flask(__name__)
CORS(app)
app.secret_key = '497ae1f18d9e328bbce350d436777d37'  # Secure key for session management

# Initialize sentiment analysis model
sentiment_analysis = pipeline("sentiment-analysis", model="w11wo/indonesian-roberta-base-sentiment-classifier")

# Connect to SQLite database
def get_db_connection():
    conn = sqlite3.connect('sentiments.db')
    conn.row_factory = sqlite3.Row
    return conn

# Create the table if it doesn't exist
with get_db_connection() as conn:
    conn.execute('''
        CREATE TABLE IF NOT EXISTS sentiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            feedback TEXT,
            sentiment TEXT,
            score REAL,
            date TIMESTAMP
        )
    ''')
    conn.commit()

def get_data_from_db():
    conn = sqlite3.connect('sentiments.db')
    query = "SELECT feedback, sentiment FROM sentiments"
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df

# Prepare Naive Bayes Model
def train_naive_bayes():
    df = get_data_from_db()
    
    if df.empty:
        return None, None  # Return None if there's no data

    X = df['feedback']
    y = df['sentiment']

    # Bagi data menjadi set pelatihan dan set pengujian
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Vectorize the text data
    vectorizer = CountVectorizer()
    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)

    # Train Naive Bayes classifier
    model = MultinomialNB()
    model.fit(X_train_vectorized, y_train)

    return model, vectorizer, X_test, y_test  # Return test data for metrics calculation

# Initialize model and vectorizer
naive_bayes_model, vectorizer, X_test, y_test = train_naive_bayes()

@app.route('/')
def my_form():
    if 'logged_in' in session:
        return render_template('form.html', name=session['name'])
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        session['logged_in'] = True
        session['name'] = request.form.get('name', 'Anonymous')
        return redirect(url_for('my_form'))
    return render_template('login.html')

@app.route('/submit', methods=['POST'])
def my_form_post():
    if 'logged_in' not in session:
        return redirect(url_for('login'))

    name = session['name']
    text1 = request.form.get('text1', '')

    if not text1.strip():
        return render_template('form.html', name=name, final="No input provided", text1=text1, sentiment_score=0)

    # Perform sentiment analysis
    sentiment_result = sentiment_analysis(text1)
    sentiment_label = sentiment_result[0]['label']
    sentiment_score = round(sentiment_result[0]['score'] * 100, 2)

    # Save sentiment result to database
    with get_db_connection() as conn:
        conn.execute(
            'INSERT INTO sentiments (name, feedback, sentiment, score, date) VALUES (?, ?, ?, ?, ?)',
            (name, text1, sentiment_label, sentiment_score, datetime.now())
        )
        conn.commit()

    return render_template('form.html', name=name, final=sentiment_label, text1=text1, sentiment_score=sentiment_score)

@app.route('/calculate_metrics', methods=['GET'])
def calculate_metrics():
    # Retrieve all sentiments from the database
    with get_db_connection() as conn:
        sentiments = conn.execute('SELECT feedback, sentiment FROM sentiments').fetchall()
    
    if not sentiments:
        return jsonify({'error': 'No data available for metrics calculation'}), 400

    # Prepare data for prediction
    feedbacks = [row['feedback'] for row in sentiments]
    actual_sentiments = [row['sentiment'] for row in sentiments]

    # Vectorize the feedback data
    X_test = vectorizer.transform(feedbacks)

    # Make predictions
    predicted_sentiments = naive_bayes_model.predict(X_test)

   # Calculate metrics manually
    TP = sum((predicted_sentiments[i] == actual_sentiments[i]) and (predicted_sentiments[i] == 'positive') for i in range(len(predicted_sentiments)))
    TN = sum((predicted_sentiments[i] == actual_sentiments[i]) and (predicted_sentiments[i] == 'negative') for i in range(len(predicted_sentiments)))
    FP = sum((predicted_sentiments[i] != actual_sentiments[i]) and (predicted_sentiments[i] == 'positive') for i in range(len(predicted_sentiments)))
    FN = sum((predicted_sentiments[i] != actual_sentiments[i]) and (predicted_sentiments[i] == 'negative') for i in range(len(predicted_sentiments)))

    # Calculate metrics
    accuracy = accuracy_score(actual_sentiments, predicted_sentiments)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    # Convert metrics to percentage
    accuracy_percentage = round(accuracy * 100, 2)
    precision_percentage = round(precision * 100, 2)
    recall_percentage = round(recall * 100, 2)
    f1_percentage = round(f1 * 100, 2)

    return jsonify({
        'accuracy': accuracy_percentage,
        'precision': precision_percentage,
        'recall': recall_percentage,
        'f1_score': f1_percentage
    })


@app.route('/results')
def view_results():
    # View all submitted sentiments
    with get_db_connection() as conn:
        sentiments = conn.execute('SELECT * FROM sentiments ORDER BY date DESC').fetchall()

    # Calculate metrics and include them in the results view
    metrics_response = calculate_metrics()  # Call the function to get metrics
    metrics = metrics_response.get_json()  # Get metrics as a dictionary
    return render_template('results.html', sentiments=sentiments, 
                           accuracy=metrics['accuracy'], 
                           precision=metrics['precision'], 
                           recall=metrics['recall'], 
                           f1=metrics['f1_score'])

@app.route('/delete/<int:id>', methods=['POST'])
def delete_sentiment(id):
    with get_db_connection() as conn:
        conn.execute('DELETE FROM sentiments WHERE id = ?', (id,))
        conn.commit()
    return redirect(url_for('view_results'))

@app.route('/edit/<int:id>', methods=['GET', 'POST'])
def edit_sentiment(id):
    with get_db_connection() as conn:
        # Ambil data sentimen berdasarkan ID
        sentiment = conn.execute('SELECT * FROM sentiments WHERE id = ?', (id,)).fetchone()

    if request.method == 'POST':
        name = request.form.get('name')
        feedback = request.form.get('feedback')

        # Lakukan analisis sentimen ulang berdasarkan feedback baru
        sentiment_result = sentiment_analysis(feedback)
        sentiment_label = sentiment_result[0]['label']
        sentiment_score = round(sentiment_result[0]['score'] * 100, 2)

        # Update data di database
        with get_db_connection() as conn:
            conn.execute('''
                UPDATE sentiments 
                SET name = ?, feedback = ?, sentiment = ?, score = ?, date = ? 
                WHERE id = ?
            ''', (name, feedback, sentiment_label, sentiment_score, datetime.now(), id))
            conn.commit()

        return redirect(url_for('view_results'))

    return render_template('edit_form.html', sentiment=sentiment)

@app.route('/api/get_sentiment', methods=['POST'])
def get_sentiment():
    data = request.get_json()
    feedback = data.get('feedback', '')
    
    if not feedback.strip():
        return jsonify({'error': 'No feedback provided'}), 400
    
    sentiment_result = sentiment_analysis(feedback)
    sentiment_label = sentiment_result[0]['label']
    sentiment_score = round(sentiment_result[0]['score'] * 100, 2)
    
    return jsonify({'sentiment': sentiment_label, 'score': sentiment_score})

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5002, threaded=True)