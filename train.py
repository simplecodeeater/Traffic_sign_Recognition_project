import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPool2D,
    Dense,
    Flatten,
    Dropout
)

from utils.data_loader import (
    load_csv_files,
    load_training_data
)

from utils.visualization import (
    plot_class_distribution,
    visualize_classes,
    visualize_training_images
)

# Load CSV files
metaDf, trainDf, testDf = load_csv_files()

# Visualizations
plot_class_distribution(trainDf, testDf)
visualize_classes(metaDf)
visualize_training_images(trainDf)

# Load image dataset
data, labels = load_training_data()

print(data.shape, labels.shape)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    random_state=42
)

# Normalize
X_train = X_train / 255.0
X_test = X_test / 255.0

# One hot encoding
y_train = to_categorical(y_train, 43)
y_test = to_categorical(y_test, 43)

# CNN Model
model = Sequential()

model.add(
    Conv2D(
        filters=32,
        kernel_size=(5,5),
        activation='relu',
        input_shape=X_train.shape[1:]
    )
)

model.add(
    Conv2D(
        filters=32,
        kernel_size=(5,5),
        activation='relu'
    )
)

model.add(MaxPool2D(pool_size=(2,2)))

model.add(Dropout(0.25))

model.add(
    Conv2D(
        filters=64,
        kernel_size=(3,3),
        activation='relu'
    )
)

model.add(
    Conv2D(
        filters=64,
        kernel_size=(3,3),
        activation='relu'
    )
)

model.add(MaxPool2D(pool_size=(2,2)))

model.add(Dropout(0.25))

model.add(Flatten())

model.add(Dense(256, activation='relu'))

model.add(Dropout(0.5))

model.add(Dense(43, activation='softmax'))

# Compile
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# Train
history = model.fit(
    X_train,
    y_train,
    batch_size=32,
    epochs=10,
    validation_data=(X_test, y_test)
)

# Save model
model.save('model/traffic_sign_model.h5')

# Accuracy graph
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.legend(['Train', 'Validation'])

plt.show()

# Loss graph
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])

plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.legend(['Train', 'Validation'])

plt.show()

# Predictions
pred = model.predict(X_test)

pred_classes = pred.argmax(axis=1)

y_true = y_test.argmax(axis=1)

accuracy = accuracy_score(y_true, pred_classes)

print("Test Accuracy:", accuracy)