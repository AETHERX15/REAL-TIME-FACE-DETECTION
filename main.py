import cv2
#Load the pre-trained Haar Cascade Classifier for face detection 
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
cap = cv2.VideoCapture(0) #opening camera

if not cap.isOpened():
    print('could not open camera')
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print('failure to capture image')
        break

    grey = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) #for better recognition

    faces = face_cascade.detectMultiScale(grey, scaleFactor=1.1, minNeighbors=5, minSize=(30,30))

    # Draw rectangles around the faces 
    for (x, y, w, h) in faces: 
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 100), 2) # Blue rectangle with thickness 2 

    cv2.imshow('face_detection - press q to quit', frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    
cap.release()
cv2.destroyAllWindows()