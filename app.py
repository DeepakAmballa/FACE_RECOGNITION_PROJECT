from flask import Flask, render_template, request, jsonify, session, redirect
import os, cv2, pickle, numpy as np, base64
from io import BytesIO
from PIL import Image
import pymongo
from werkzeug.security import generate_password_hash, check_password_hash
app = Flask(__name__)
app.secret_key = 'deepak123'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models')
protoPath = os.path.join(MODEL_PATH, "deploy.prototxt")
modelPath = os.path.join(MODEL_PATH, "res10_300x300_ssd_iter_140000.caffemodel")
embedderPath = os.path.join(MODEL_PATH, "openface_nn4.small2.v1.t7")

detector = cv2.dnn.readNetFromCaffe(protoPath, modelPath)
embedder = cv2.dnn.readNetFromTorch(embedderPath)

client = pymongo.MongoClient("mongodb://localhost:27017/")
db = client["face_recognition"]
users_collection = db["users"]

def load_encodings():
    encodings, names = [], []
    for user in users_collection.find():
        encodings.append(pickle.loads(user['face_id_embedding']))
        names.append(user['username'])
    return encodings, names

known_encodings, known_names = load_encodings()

def decode_base64_image(data_url):
    image_data = base64.b64decode(data_url.split(",")[1])
    image = Image.open(BytesIO(image_data)).convert('RGB')
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['POST'])
def register():
    form = request.form
    user = {
        "username": form['username'],
        "age": int(form['age']),
        "gender": form['gender'],
        "mobile": form['mobile'],
        "email": form['email'],
        "password": generate_password_hash(form['password'])
    }
    session['pending_user'] = user
    return jsonify({"success": True, "message": "Details saved. Proceed to face capture."})

@app.route('/camera_capture')
def camera_capture():
    if 'pending_user' not in session:
        return redirect('/')
    return render_template('camera_capture.html')

@app.route('/capture_face', methods=['POST'])
def capture_face():
    global known_encodings, known_names
    if 'pending_user' not in session:
        return jsonify({"success": False, "message": "Session expired."})

    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({"success": False, "message": "Invalid image format."}), 415

    frame = decode_base64_image(data['image'])
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                 (300, 300), (104.0, 177.0, 123.0))
    detector.setInput(blob)
    detections = detector.forward()

    if len(detections) > 0:
        i = np.argmax(detections[0, 0, :, 2])
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            face = frame[int(box[1]):int(box[3]), int(box[0]):int(box[2])]
            if face.size == 0:
                return jsonify({"success": False, "message": "Invalid face region."})
            face_blob = cv2.dnn.blobFromImage(face, 1.0 / 255, (96, 96), (0, 0, 0),
                                              swapRB=True, crop=False)
            embedder.setInput(face_blob)
            vec = embedder.forward().flatten()
            pickle_encoding = pickle.dumps(vec)

            user_data = session.pop('pending_user')
            user_data['face_id_embedding'] = pickle_encoding
            users_collection.insert_one(user_data)

            known_encodings.append(vec)
            known_names.append(user_data["username"])
            session["user"] = user_data["username"]

            return jsonify({"success": True, "message": "Face registered successfully."})
    return jsonify({"success": False, "message": "Face not detected."})

@app.route('/camera_verify')
def camera_verify():
    return render_template('camera_verify.html')

@app.route('/verify_face', methods=['POST'])
def verify_face():
    global known_encodings, known_names

    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({"success": False, "message": "Invalid image format."}), 415

    frame = decode_base64_image(data['image'])
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                 (300, 300), (104.0, 177.0, 123.0))
    detector.setInput(blob)
    detections = detector.forward()

    if len(detections) > 0:
        i = np.argmax(detections[0, 0, :, 2])
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            face = frame[int(box[1]):int(box[3]), int(box[0]):int(box[2])]
            if face.size == 0:
                return jsonify({"success": False, "message": "Invalid face."})
            face_blob = cv2.dnn.blobFromImage(face, 1.0 / 255, (96, 96),
                                              (0, 0, 0), swapRB=True, crop=False)
            embedder.setInput(face_blob)
            vec = embedder.forward().flatten()

            distances = np.linalg.norm(np.array(known_encodings) - vec, axis=1)
            idx = np.argmin(distances)

            if distances[idx] < 0.6:
                session["user"] = known_names[idx]
                return jsonify({"success": True, "message": f"Welcome {known_names[idx]}!"})
    return jsonify({"success": False, "message": "Face not recognized."})

@app.route('/profile')
def profile():
    if 'user' not in session:
        return redirect('/')
    user = users_collection.find_one({'username': session['user']})
    return render_template('profile.html', user=user)

@app.route('/update_profile', methods=['POST'])
def update_profile():
    if 'user' not in session:
        return redirect('/')
    form = request.form
    users_collection.update_one(
        {'username': session['user']},
        {'$set': {
            'age': int(form['age']),
            'gender': form['gender'],
            'mobile': form['mobile'],
            'email': form['email']
        }}
    )
    return redirect('/profile')



@app.route('/logout')
def logout():
    session.clear()
    return redirect('/')

if __name__ == '__main__':
    import webbrowser
    webbrowser.open("http://127.0.0.1:5000/")
    app.run(debug=True)
