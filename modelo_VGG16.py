
# modelo_VGG16.py
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras import layers
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay, matthews_corrcoef

target_size = (120, 120)
batch_size = 8
epochs = 50

labels = ['000', '002', '003', '004', '005', '006',
          '007', '008', '009', '00A', '00J', '00K',
          '00Q', 'corazones', 'picas', 'rombos',
          'treboles', 'variados']

# prepara las imágenes de entrenamiento
datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=18,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    vertical_flip=True
)

train_ds = datagen.flow_from_directory(
    './Motifs_train/',
    classes=labels,
    target_size=target_size,
    batch_size=batch_size,
    class_mode='categorical'
)

val_ds = datagen.flow_from_directory(
    './Motifs_train/',
    classes=labels,
    target_size=target_size,
    batch_size=batch_size,
    class_mode='categorical'
)

# prepara las imágenes de test
datagen_test = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

test_ds = datagen_test.flow_from_directory(
    './Motifs_test/',
    classes=labels,
    target_size=target_size,
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

# carga la red con los pesos de imagenet
base = VGG16(
    weights='imagenet',
    include_top=False,
    input_shape=(120, 120, 3)
)

# permite entrenar todas las capas
base.trainable = True

# adapta la salida a nuestras clases
model = Sequential([
    base,
    layers.Flatten(),
    layers.Dense(200, activation='relu'),
    layers.Dense(len(labels), activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.00001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# entrena la red
H = model.fit(
    train_ds,
    epochs=epochs,
    validation_data=val_ds,
    verbose=1
)

# guarda el modelo
model.save('VGG16.keras')

# representa el entrenamiento
plt.style.use('ggplot')
plt.figure()

plt.plot(np.arange(epochs), H.history['loss'],
         label='train_loss')

plt.plot(np.arange(epochs), H.history['val_loss'],
         label='val_loss')

plt.plot(np.arange(epochs), H.history['accuracy'],
         label='train_acc')

plt.plot(np.arange(epochs), H.history['val_accuracy'],
         label='val_acc')

plt.title('Training Loss and Accuracy - VGG16')
plt.xlabel('Epoch #')
plt.ylabel('Loss/Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig('entrenamiento_VGG16.png', dpi=300)
plt.close()

# evalúa el modelo
loss, acc = model.evaluate(test_ds)

test_ds.reset()
predictions = model.predict(test_ds)

pred = predictions.argmax(axis=1)
real = test_ds.classes

indices = list(range(len(labels)))

report = classification_report(
    real, pred,
    labels=indices,
    target_names=labels,
    zero_division=0
)

cm = confusion_matrix(real, pred, labels=indices)
MCC = matthews_corrcoef(real, pred)

aciertos = np.sum(real == pred)
fallos = len(real) - aciertos

print('\n--- RESULTADOS VGG16 ---')
print('Imágenes de test:', len(real))
print('Aciertos:', aciertos)
print('Fallos:', fallos)
print(f'Tasa de aciertos: {acc*100:.2f}%')
print('Test loss:', loss)
print('MCC:', MCC)

print('\nClassification report:')
print(report)

print('\nConfusion Matrix:')
print(cm)

# guarda los resultados
with open('resultados_VGG16.txt', 'w', encoding='utf-8') as f:
    f.write('RESULTADOS VGG16\n\n')
    f.write(f'Épocas: {epochs}\n')
    f.write(f'Imágenes de test: {len(real)}\n')
    f.write(f'Aciertos: {aciertos}\n')
    f.write(f'Fallos: {fallos}\n')
    f.write(f'Tasa de aciertos: {acc*100:.2f}%\n')
    f.write(f'Test loss: {loss:.4f}\n')
    f.write(f'MCC: {MCC:.4f}\n\n')
    f.write(report)
    f.write('\nConfusion Matrix:\n')
    f.write(str(cm))

# muestra la matriz de confusión
fig, ax = plt.subplots(figsize=(12, 10))

cm_display = ConfusionMatrixDisplay(
    cm, display_labels=labels
)

cm_display.plot(ax=ax, values_format='d')

plt.setp(ax.get_xticklabels(), rotation=90)

ax.set_title('Matriz de confusión VGG16')
ax.set_xlabel('Clase predicha')
ax.set_ylabel('Clase real')

plt.tight_layout()
plt.savefig('matriz_confusion_VGG16.png', dpi=300)
plt.show()
