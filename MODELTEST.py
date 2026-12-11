import cv2
from pathlib import Path
from ultralytics import YOLO

# Testing Configuration

MODEL_PATH = Path(                              # file directory for the trained model
    "Runs/Detect/TrafficSignTraining/weights/best.pt"
)

CONFIDENCE_THRESHOLD = 0.35                     # minimum confidence required for a sign to be detected

# Loading Trained Model

def load_model():
    if not MODEL_PATH.exists():                 # check if the trained model exists, if not throw an exception
        raise FileNotFoundError(
            f"Could not find trained model: {MODEL_PATH}\n"
            "Run train_model.py first."
        )

    print("Loading trained YOLO model...")

    model = YOLO(str(MODEL_PATH))               # load the previously trained YOLO model

    print("Model loaded successfully!")

    return model

# Testing User Image

def test_image(model, image_path):
    image_path = Path(image_path).expanduser().resolve()  # convert the image path into an absolute file path

    print(f"Image path: {image_path}")
    print(f"File exists: {image_path.exists()}")
    print(f"Is file: {image_path.is_file()}")

    if not image_path.is_file():                # check if the image provided by the user exists
        print("\nError: Image file does not exist.")
        return

    image = cv2.imread(str(image_path))         # read the image using OpenCV

    if image is None:                           # if the image could not be read, return to the main program
        print("\nError: Could not read image.")
        return

    print(f"\nTesting image: {image_path.name}")

    results = model.predict(                    # run the trained YOLO model on the image using the following parameters
        source=image,
        conf=CONFIDENCE_THRESHOLD,
        imgsz=640,
        max_det=100,
        device=0 if __import__("torch").cuda.is_available() else "cpu",    # use the GPU if available, otherwise use the CPU
        verbose=False
    )

    result = results[0]

    # Displaying Detections

    if len(result.boxes) == 0:                  # check if any signs were detected in the image

        print("\nNo traffic signs detected.")

    else:

        print("\nTraffic signs detected:")

        for box in result.boxes:

            class_id = int(box.cls[0])          # get the class ID of the detected sign

            confidence = float(box.conf[0])     # get the confidence of the detected sign

            class_name = model.names[class_id]    # get the name of the sign based on the class ID

            print(
                f"- {class_name}: "
                f"{confidence * 100:.2f}% confidence"
            )

    # Drawing Detection Results

    annotated_image = result.plot()             # draw the boxes for the signs detected above the confidence threshold

    output_path = image_path.parent / (         # create the output file name based on the original image name
        image_path.stem + "_detected.jpg"
    )

    success = cv2.imwrite(                      # save the image with the detected signs
        str(output_path),
        annotated_image
    )

    if success:                                 # confirm image output to the user
        print(f"\nResult saved to: {output_path}")
    else:
        print("\nError: Could not save the result image.")

    cv2.imshow(                                 # display the image with the detected signs to the user
        "Traffic Sign Detection",
        annotated_image
    )

    print("\nPress any key to close the image window.")

    cv2.waitKey(0)                              # wait for the user to press a key before closing the image
    cv2.destroyAllWindows()

# Main Program

# Main Program

if __name__ == "__main__":

    model = load_model()

    while True:

        print("\n================================")
        print("       TRAFFIC SIGN TESTER")
        print("================================")

        image_path = input(                     # get the file directory of the image from the user
            "\nEnter image path (or type 'exit' to quit): "
        ).strip()

        if image_path.startswith("&"):          # remove the PowerShell command prefix if present (added this sicne i had several issues with this)
            image_path = image_path[1:].strip()

        image_path = image_path.strip('"').strip("'")  # remove any extra quotation marks

        if image_path.lower() == "exit":        # if the user enters exit, stop the program
            print("Exiting program.")
            break

        test_image(model, image_path)           # run the model on the image provided by the user