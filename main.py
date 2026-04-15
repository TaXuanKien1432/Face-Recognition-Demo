import cv2
import face_recognition
import pickle
import os
import time

ENCODINGS_FILE = "encodings.pkl"

def load_data():
    if os.path.exists(ENCODINGS_FILE):
        with open(ENCODINGS_FILE, "rb") as f:
            return pickle.load(f)
    return {"encodings": [], "names": []}

def save_data(data):
    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump(data, f)

def signup():
    name = input("Enter your name: ")

    video = cv2.VideoCapture(0)

    stable_frames = 0
    last_face = None

    while True:
        ret, frame = video.read()

        if not ret or frame is None:
            continue

        small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        faces = face_recognition.face_locations(rgb)

        if len(faces) > 0:
            (top, right, bottom, left) = faces[0]
            current_face = (top, right, bottom, left)

            if last_face is not None:
                diff = sum(abs(a - b) for a, b in zip(current_face, last_face))

                if diff < 10:
                    stable_frames += 1
                else:
                    stable_frames = 0
                
            last_face = current_face

            if stable_frames > 30:
                print("Capturing...")

                encoding = face_recognition.face_encodings(rgb, faces)[0]

                data = load_data()
                data["encodings"].append(encoding)
                data["names"].append(name)
                save_data(data)

                print(f"{name} registered successfully")
                break
        
        else:
            stable_frames = 0
            last_face = None

        cv2.putText(frame, "Hold still...", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Signup", frame)

        if cv2.waitKey(1) == 27:
            break

    video.release()
    cv2.destroyAllWindows()

def login():
    data = load_data()

    if len(data["encodings"]) == 0:
        print("No users registered yet")
        return
    
    video = cv2.VideoCapture(0)
    print("Looking for face...")

    start_time = time.time()

    while True:
        ret, frame = video.read()

        if not ret or frame is None:
            continue

        small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        faces = face_recognition.face_locations(rgb)
        encodings = face_recognition.face_encodings(rgb, faces)

        for (top, right, bottom, left), encoding in zip(faces, encodings):
            matches = face_recognition.compare_faces(data["encodings"], encoding)

            name = "Unknown"
            if True in matches:
                idx = matches.index(True)
                name = data["names"][idx]

                print(f"[{time.strftime('%H:%M:%S')}] {name} checked in")

                top *= 2
                right *= 2
                bottom *= 2
                left *= 2

                label = f"{name} - Access Granted"

                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                cv2.imshow("Login", frame)
                cv2.waitKey(1500)

                video.release()
                cv2.destroyAllWindows()
                return
        
        cv2.putText(frame, "Scanning...", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Login", frame)

        if time.time() - start_time > 8:
            print("No match found")
            break

        if cv2.waitKey(1) == 27:
            break

    video.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    if os.path.exists(ENCODINGS_FILE):
        os.remove(ENCODINGS_FILE)

    while True:
        print("\n1. Signup")
        print("2. Login")
        print("3. Exit")

        choice = input("Choose: ")

        if choice == "1":
            signup()
        elif choice == "2":
            login()
        elif choice == "3":
            break


