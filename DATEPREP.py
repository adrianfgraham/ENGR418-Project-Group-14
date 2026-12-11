import random
import shutil
from pathlib import Path

# Data Configuration

SOURCE_DIR = Path("DataSet")         # data set file directory
OUTPUT_DIR = Path("ModelData")       # output data Set file directory

TRAIN_RATIO = 0.80          # ratio of training data vs testing data
RANDOM_SEED = 20261118      # random seed to shuffle the training and testing images

CLASS_NAMES = [             # initialize the names of the signs we are detecting
    "Warning Sign",
    "Danger Sign",
    "Signal Sign",
    "Other Sign"
]

# Organizing Dataset

def prepare_dataset():

    if not SOURCE_DIR.exists():             # check if the fodler for the dataset exists
        raise FileNotFoundError(
            f"Could not find the dataset folder: {SOURCE_DIR}"
        )

    images = [                              # save the file for later
        file for file in SOURCE_DIR.iterdir()
        if file.is_file() and (file.suffix.lower() == ".jpg")
    ]

    if not images:                          # if no images were detected, throw an exception
        raise FileNotFoundError("No images were found in the ts folder.")

    for image in images:                    # check that all the images have a corresponding .txt file for model training
        label = image.with_suffix(".txt")

        if not label.exists():              # if no corresponding .txt file exists, throw an exception
            raise FileNotFoundError(
                f"Missing annotation file for {image.name}"
            )

    random.seed(RANDOM_SEED)                # shuffle the images for the following train/test split
    random.shuffle(images)

    split_index = int(len(images) * TRAIN_RATIO)    # split the image dataset into the train and test data split

    train_images = images[:split_index]
    val_images = images[split_index:]

    print(f"Total images: {len(images)}")           # verify the image count to the user
    print(f"Training images: {len(train_images)}")
    print(f"Validation images: {len(val_images)}")

    if OUTPUT_DIR.exists():                 # if a previously generated dataset exists, replace it
        shutil.rmtree(OUTPUT_DIR)

    def organize_images(image_list, split):

        image_folder = OUTPUT_DIR / "images" / split        # organize the split train and test data into subfolder, each with separated image and text files   
        label_folder = OUTPUT_DIR / "labels" / split

        image_folder.mkdir(parents=True, exist_ok=True)
        label_folder.mkdir(parents=True, exist_ok=True)

        for image in image_list:

            label = image.with_suffix(".txt")

            shutil.copy2(                   # copy the images into their respective image folder
                image,
                image_folder / image.name
            )

            shutil.copy2(                   # copy the text files into their respective text file folder
                label,
                label_folder / label.name
            )

    organize_images(train_images, "train")  # run the folder organization for both the images and labels
    organize_images(val_images, "val")

    print("\nDataset folders created successfully.") # confirm folder output

    yaml_content = f"""                     
path: {OUTPUT_DIR.resolve().as_posix()}

train: images/train
val: images/val

names:
  0: Warning Sign
  1: Danger Sign
  2: Signal Sign
  3: Other Sign
"""

    yaml_path = OUTPUT_DIR / "data.yaml"    # create .yaml file based on the previous text, used for the YOLO training config

    yaml_path.write_text(
        yaml_content.strip(),               # remove any extra whitespaces just in case
        encoding="utf-8"
    )

    print(f"YOLO configuration created: {yaml_path}")   #confirm .yaml file creation
    print("\nDataset preparation complete!")            # confirm data set prep

# Main Program

if __name__ == "__main__":
    prepare_dataset()
