from tensorflow.keras.applications.vgg16 import preprocess_input
from predecir_CNN import predecir

if __name__ == '__main__':

    # carga y evalua el modelo vgg16
    predecir('VGG16', 'VGG16.keras', preprocess_input)