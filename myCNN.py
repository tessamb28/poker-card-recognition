
# myCNN.py
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

target_size = (120, 120)
batch_size = 32
epochs = 50

labels_txt = ['000', '002', '003', '004', '005', '006',
              '007', '008', '009', '00A', '00J', '00K',
              '00Q', 'corazones', 'picas', 'rombos',
              'treboles', 'variados']

dataset_path = './Motifs_train/'
min_num_samples = 5

# comprueba las muestras de cada clase
labels = []

print('Imágenes por clase:')

for label in labels_txt:
    ruta = os.path.join(dataset_path, label)
    num_samples = len([f for f in os.listdir(ruta)
                       if f.lower().endswith('.png')])

    print(label, ':', num_samples)

    if num_samples >= min_num_samples:
        labels.append(label)

print('\nClases seleccionadas:', labels)
print('Número de clases:', len(labels))

# genera las imágenes de entrenamiento y validación
datagen = ImageDataGenerator(
    rotation_range=18,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    vertical_flip=True,
    rescale=1./255
)

print('\ntrain_ds:')

train_ds = datagen.flow_from_directory(
    './Motifs_train/',
    classes=labels,
    target_size=target_size,
    batch_size=batch_size,
    class_mode='categorical'
)

print('\nval_ds:')

val_ds = datagen.flow_from_directory(
    './Motifs_train/',
    classes=labels,
    target_size=target_size,
    batch_size=batch_size,
    class_mode='categorical'
)

# normaliza las imágenes de test
datagen = ImageDataGenerator(rescale=1./255)

print('\ntest_ds:')

test_ds = datagen.flow_from_directory(
    './Motifs_test/',
    classes=labels,
    target_size=target_size,
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

print('\nImágenes de entrenamiento:', train_ds.samples)
print('Imágenes de validación:', val_ds.samples)
print('Imágenes de test:', test_ds.samples)
print('Clases:', train_ds.num_classes)
print('Tamaño de las imágenes:', train_ds.image_shape)

#código añadido a myCNN.py
from tensorflow.keras.models import Sequential
from tensorflow.keras import layers, Input
from tensorflow.keras.optimizers import SGD


def myCNN(width, height, depth, classes):

    inputShape = (height, width, depth)

    model = Sequential()
    model.add(Input(shape=inputShape))

    model.add(layers.Conv2D(filters=64, kernel_size=(3,3),
              padding="same", activation="relu", name="Conv2D1"))
    model.add(layers.MaxPool2D(pool_size=(2,2),
              strides=(2,2), name="MaxPool2D1"))

    model.add(layers.Conv2D(filters=64, kernel_size=(3,3),
              padding="same", activation="relu", name="Conv2D2"))
    model.add(layers.MaxPool2D(pool_size=(2,2),
              strides=(2,2), name="MaxPool2D2"))

    model.add(layers.Conv2D(filters=32, kernel_size=(3,3),
              padding="same", activation="relu", name="Conv2D3"))
    model.add(layers.MaxPool2D(pool_size=(2,2),
              strides=(2,2), name="MaxPool2D3"))

    model.add(layers.Conv2D(filters=16, kernel_size=(3,3),
              padding="same", activation="relu", name="Conv2D4"))
    model.add(layers.MaxPool2D(pool_size=(2,2),
              strides=(2,2), name="MaxPool2D4"))

    model.add(layers.Flatten(name="Flatten"))
    model.add(layers.Dense(units=200, activation="relu",
              name="Dense1"))
    model.add(layers.Dense(units=classes, activation="softmax",
              name="FinalStage"))

    return model


# crea el modelo
model = myCNN(target_size[0], target_size[1], 3, train_ds.num_classes)

# compila el modelo
model.compile(loss='categorical_crossentropy',
              optimizer=SGD(0.005), metrics=['accuracy'])

# muestra la estructura de la red
model.summary()

#código añadido a myCNN.py ej5
import numpy as np
import matplotlib.pyplot as plt

# entrena la red
print('Entrenando la red...')

H = model.fit(train_ds, epochs=epochs,
              validation_data=val_ds, verbose=1)

# guarda el modelo entrenado
model.save('./myCNN.h5')

# muestra la evolución del entrenamiento
plt.style.use('ggplot')
plt.figure()

plt.plot(np.arange(0, epochs), H.history['loss'],
         label='train_loss')

plt.plot(np.arange(0, epochs), H.history['val_loss'],
         label='val_loss')

plt.plot(np.arange(0, epochs), H.history['accuracy'],
         label='train_acc')

plt.plot(np.arange(0, epochs), H.history['val_accuracy'],
         label='val_acc')

plt.title('Training Loss and Accuracy')
plt.xlabel('Epoch #')
plt.ylabel('Loss/Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig('entrenamiento_CNN.png', dpi=300)
plt.show()
