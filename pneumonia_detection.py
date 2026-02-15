import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# Constants
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.0001
DATASET_PATH = 'dataset' # Update this path to your actual dataset location

def check_environment():
    print(f"TensorFlow Version: {tf.__version__}")
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"GPUs Detected: {len(gpus)}")
    else:
        print("No GPU detected. Running on CPU.")

def load_data(data_dir):
    """
    Loads data from train/test/val directories using ImageDataGenerator.
    Assumes structure:
        data_dir/
            train/
                NORMAL/
                PNEUMONIA/
            test/
                ...
            val/
                ...
    """
    # Data Augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    # Only rescaling for validation/test
    val_test_datagen = ImageDataGenerator(rescale=1./255)

    try:
        train_generator = train_datagen.flow_from_directory(
            os.path.join(data_dir, 'train'),
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='binary'
        )

        val_generator = val_test_datagen.flow_from_directory(
            os.path.join(data_dir, 'val'),
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='binary'
        )

        test_generator = val_test_datagen.flow_from_directory(
            os.path.join(data_dir, 'test'),
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='binary',
            shuffle=False
        )
        
        return train_generator, val_generator, test_generator
        
    except FileNotFoundError as e:
        print(f"Error loading data: {e}")
        print(f"Please ensure your dataset is at '{data_dir}' with train/val/test subdirectories.")
        return None, None, None

def build_model():
    """
    Builds a model using ResNet50 pretrained on ImageNet.
    """
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=IMG_SIZE + (3,))
    
    # Freeze base model layers
    base_model.trainable = False 

    # Custom Classification Head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(1, activation='sigmoid')(x) # Binary classification

    model = Model(inputs=base_model.input, outputs=predictions)
    
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    return model

if __name__ == "__main__":
    print("Initializing Pneumonia Detection Project...")
    check_environment()
    
    # 1. Build Model
    print("\nBuilding ResNet50 Model...")
    model = build_model()
    model.summary()
    
    # 2. Load Data (Commented out until dataset is present)
    # print("\nLoading Data...")
    # train_gen, val_gen, test_gen = load_data(DATASET_PATH)
    
    # 3. Train (Example)
    # if train_gen:
    #     history = model.fit(
    #         train_gen,
    #         epochs=EPOCHS,
    #         validation_data=val_gen
    #     )
