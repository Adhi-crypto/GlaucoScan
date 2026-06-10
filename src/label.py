from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

train_dir = "data/raw/rimone_dl/train"

gen = ImageDataGenerator().flow_from_directory(
    train_dir,
    target_size=(224,224),
    class_mode="binary"
)

print(gen.class_indices)
