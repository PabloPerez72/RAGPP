from flask import Flask, render_template, request, jsonify
from rag import ask_rag

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.json
    if not data or "message" not in data:
        return jsonify({"error": "Mensaje no proporcionado"}), 400
    
    user_message = data["message"]
    # Llamar a la función del RAG pre-cargado
    respuesta = ask_rag(user_message)
    
    return jsonify({"response": respuesta})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
