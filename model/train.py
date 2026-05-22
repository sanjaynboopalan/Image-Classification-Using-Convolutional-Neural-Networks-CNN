import tensorflow as tf
from tensorflow.keras import layers, models, datasets
import numpy as np
import matplotlib.pyplot as plt
import os

def create_model():
    model = models.Sequential([
        # Data augmentation built-in as preprocessing layers
        # Since MNIST is small and centered, we keep augmentation light
        layers.RandomRotation(0.05, input_shape=(28, 28, 1)),
        layers.RandomZoom(0.05),
        
        # Conv block 1
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),

        # Conv block 2
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Flatten and Dense
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(10, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def main():
    print("Loading MNIST dataset...")
    (train_images, train_labels), (test_images, test_labels) = datasets.mnist.load_data()

    # Reshape and normalize images
    train_images = train_images.reshape((60000, 28, 28, 1)).astype('float32') / 255
    test_images = test_images.reshape((10000, 28, 28, 1)).astype('float32') / 255

    print("Building model...")
    model = create_model()
    model.summary()

    print("Training model...")
    # Add early stopping to prevent overfitting
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', 
        patience=3, 
        restore_best_weights=True
    )

    history = model.fit(
        train_images, train_labels, 
        epochs=15, 
        batch_size=64,
        validation_data=(test_images, test_labels),
        callbacks=[early_stopping]
    )

    print("Evaluating model...")
    test_loss, test_acc = model.evaluate(test_images,  test_labels, verbose=2)
    print(f"\\nTest accuracy: {test_acc:.4f}")

    if test_acc >= 0.95:
        print("Model achieved >95% accuracy!")
    else:
        print("Model did not achieve >95% accuracy. Consider longer training or different architecture.")

    # Save the model
    model_path = os.path.join(os.path.dirname(__file__), '..', 'backend', 'mnist_cnn_model.keras')
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)
    print(f"Model saved to {model_path}")

if __name__ == '__main__':
    main()
