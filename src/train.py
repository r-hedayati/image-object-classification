# Project for Machine Learning - ENEL 645 #
	# REZA HEDAYATI #


import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import glob

from __future__ import absolute_import, division, print_function, unicode_literals
import tensorflow as tf



CLASS_LIST = ['ship', 'vehicle', 'airplane']

IMAGE_SIZE = 120
IMAGE_MARGIN_SIZE = 0

ANNOTATION_PATH = "/home/ubuntu/ml/dataSet/annotations"
IMAGES_DEPO_PATH = "/home/ubuntu/ml/dataSet/train-images"
CROPPED_IMAGE_PATH = "/home/ubuntu/ml/processedDataSet/train-images"
CROPPED_IMAGE_LABEL = "/home/ubuntu/ml/processedDataSet/train-label"
SRC_IMG_TO_CRP_IMG = os.environ["SRC_TO_CRP_MAP_PATH"]
CSV_FILE_NAME = "train-label.csv"

TRAIN_DATA_DIRECTORY = "/home/ubuntu/ml/processedDataSet/train-images"
TEST_DATA_DIRECTORY = "/home/ubuntu/ml/processedDataSet/test-images"
TRAIN_LABEL_FILE = "/home/ubuntu/ml/processedDataSet/train-label/train-label.csv"
TEST_LABEL_FILE = "/home/ubuntu/ml/processedDataSet/test-label/test-label.csv"

FIRST_LAYER_FILTERS = 20
SECOND_LAYER_FILTERS = 30
THIRD_LAYER_FILTERS = 40
NUMBER_OF_EPOCHS = 100

def initialize_data_frames(train_image_directory, train_label_file):
    train_images = sorted(glob.glob("{}/*.jpg".format(train_image_directory)))
    att_index_map = {"ship": 0, "vehicle": 1, "airplane": 2}

    data_train = []
    for imagefile in train_images:
        image = Image.open(imagefile)
        image = np.asarray(image) / 255.0
        data_train.append(image)
    data_train = np.array(data_train)

    label_train = pd.read_csv(train_label_file)
    label_train = label_train['class']
    label_train = np.vectorize(att_index_map.get)(label_train)
    label_train = label_train.reshape(len(label_train), -1)
    label_train_cat = tf.keras.utils.to_categorical(label_train)

    return data_train, label_train, label_train_cat


def create_model(input_shape=(ProjectConstants.IMAGE_SIZE, ProjectConstants.IMAGE_SIZE, 3)
                 , number_of_label_classes=3
                 , first_conv_filters=FIRST_LAYER_FILTERS
                 , second_conv_filters=SECOND_LAYER_FILTERS
                 , third_conv_filters=THIRD_LAYER_FILTERS):

    model = tf.keras.models.Sequential()
    model.add(tf.keras.layers.Conv2D(30, (3, 3) , padding='same', activation='relu', input_shape=input_shape))
    model.add(tf.keras.layers.MaxPooling2D((2, 2)))
    model.add(tf.keras.layers.Dropout(0.25))

    model.add(tf.keras.layers.Conv2D(60, (3, 3), padding='same', activation='relu'))

    model.add(tf.keras.layers.Conv2D(60, (3, 3), padding='same', activation='relu'))
    model.add(tf.keras.layers.MaxPooling2D((2, 2)))

    model.add(tf.keras.layers.Flatten())

    model.add(tf.keras.layers.Dense(60, activation='relu'))
    model.add(tf.keras.layers.Dropout(0.25))

    model.add(tf.keras.layers.Dense(number_of_label_classes, activation='softmax'))

    model.summary()
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    return model


def train_model(data_train, label_train_cat, model, epochs=20, batch_size=256):
    temp_history = model.fit(data_train, label_train_cat, epochs=epochs, validation_split=0.5, batch_size=batch_size)
    return temp_history, model


if __name__ == '__main__':
    train_image_directory = TRAIN_DATA_DIRECTORY
    train_label_file = TRAIN_LABEL_FILE

    data_train, label_train, label_train_cat = initialize_data_frames(train_image_directory, train_label_file)

    model = create_model()
    history, model = train_model(data_train, label_train_cat, model, epochs=12, batch_size=300)

    plt.plot(history.history['acc'])
    plt.title('Model TRAIN accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train'], loc='upper left')
    plt.figure()


    train_loss, train_acc = model.evaluate(data_train, label_train_cat, verbose=2)

    print("Train Loss: {}, Train Accuracy: {}".format(train_loss, train_acc))
    
    model.save('./model.h5')
