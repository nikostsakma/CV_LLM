from flask import Flask, request, jsonify, render_template
import live
# Initialize the Flask app
app = Flask(__name__)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/ask', methods=['POST'])
def ask():
    try:
        # Extract the query from the JSON data
        data = request.get_json()
        query = data.get('query', '')  # If no 'query' is found, default to an empty string
        if not query:
            return jsonify({'error': 'No query provided'}), 400  # Handle if query is empty

        # Generate response from the live module
        response = live.retrieve_and_generate(query)
        print("Response:", response)  # Log the response for debugging
        return jsonify({'response': response})

    except Exception as e:
        # Return error message if something goes wrong
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)

