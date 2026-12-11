from pathlib import Path
import torch
from ultralytics import YOLO

# Training Configuration

DATA_YAML = Path("ModelData/data.yaml")    # file directory for the YOLO training config

MODEL_NAME = "yolov8n.pt"                       # initialize the pretrained YOLO model

EPOCHS = 10                                    # maximum number of epochs for model training (more takes longer)
IMAGE_SIZE = 640                                # image size used for model training
BATCH_SIZE = 16                                 # number of images per training batch

RUN_NAME = "TrafficSignTraining"              # output folder name for the training run

# Training Model

def train_model():

    if not DATA_YAML.exists():                  # check if the .yaml file for model training exists
        raise FileNotFoundError(
            "Could not find data.yaml. "
            "Run DATAPREP.py first."
        )

    if torch.cuda.is_available():               # check if a GPU is available for model training, otherwise use the CPU
        device = 0

        print("GPU detected!")
        print(f"Using: {torch.cuda.get_device_name(0)}")

    else:
        device = "cpu"

        print("No CUDA GPU detected.")
        print("Training will use the CPU. (GPU is reccomended for speed)")

    print("\nLoading YOLOv8 model...")

    model = YOLO(MODEL_NAME)                    # load the YOLO model for training

    print("\nStarting model training...\n")

    model.train(                                # run model training using the following parameters
        data=str(DATA_YAML.resolve()),

        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,

        device=device,

        workers=0,                              # set to 0 to avoid multiprocessing issues on Windows

        name=RUN_NAME,

        patience=20,                            # stop model training if validation performance has not improved for 20 epochs

        save=True,                              # save the model weights during training

        verbose=True                            # display the model training progress to the user
    )

    # Model Output

    best_model = Path(model.trainer.save_dir) / "weights" / "best.pt"       # save the file directory for the best trained model

    print("\nTraining complete!")               # confirm model training is complete

    if best_model.exists():                     # check if the trained model file exists
        print(f"Best model saved at: {best_model.resolve()}")
    else:
        print("Training finished, but best.pt was not found.")
        print("Check the training output directory.")

# Main Program

if __name__ == "__main__":
    train_model()
