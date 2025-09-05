# Project for Machine Learning - ENEL 645 #
	# REZA HEDAYATI MAJDABADI #



import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from __future__ import absolute_import, division, print_function, unicode_literals
import tensorflow as tf

from sklearn.metrics import confusion_matrix, accuracy_score

from PIL import Image
import glob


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





def initialize_data_frames(test_image_directory, test_label_file):
    test_images = sorted(glob.glob("{}/*.jpg".format(test_image_directory)))
    att_index_map = {"ship": 0, "vehicle": 1, "airplane": 2}

    i = 0

    data_test = []
    for imagefile in test_images:
        image = Image.open(imagefile)
        image = np.asarray(image) / 255.0
        data_test.append(image)
        i = i + 1
        if (i >= 40000): 
            break
    data_test = np.array(data_test)

    label_test = pd.read_csv(test_label_file)
    label_test = label_test['class']
    label_test = np.vectorize(att_index_map.get)(label_test)
    label_test = label_test.reshape(len(label_test), -1)
    label_test = label_test[:40000]
    label_test_cat = tf.keras.utils.to_categorical(label_test)

    return data_test, label_test, label_test_cat



def initialize_data_frames2(test_image_directory, test_label_file):
    test_images = sorted(glob.glob("{}/*.jpg".format(test_image_directory)))
    att_index_map = {"ship": 0, "vehicle": 1, "airplane": 2}

    i = 0

    data_test = []
    for imagefile in test_images:
        i = i + 1
        if (i <= 40000): continue
        image = Image.open(imagefile)
        image = np.asarray(image) / 255.0
        data_test.append(image)
    data_test = np.array(data_test)

    label_test = pd.read_csv(test_label_file)
    label_test = label_test['class']
    label_test = np.vectorize(att_index_map.get)(label_test)
    label_test = label_test.reshape(len(label_test), -1)
    label_test = label_test[40000:]
    label_test_cat = tf.keras.utils.to_categorical(label_test)

    return data_test, label_test, label_test_cat



if __name__ == '__main__':
    test_image_directory = TEST_DATA_DIRECTORY
    test_label_file = TEST_LABEL_FILE
    model_name = os.environ['MODEL_FILE']

    data_test, label_test, label_test_cat = initialize_data_frames(test_image_directory, test_label_file)
    model = tf.keras.models.load_model(model_name)

    test_loss, test_acc = model.evaluate(data_test, label_test_cat, verbose=2)
    print("Test Loss: {}, Test Accuracy: {}".format(test_loss, test_acc))
    
    label_pred_test = model.predict_classes(data_test)
    conf_mat_test = confusion_matrix(label_pred_test, label_test)

    print("Confusion matrix1: ")
    print(conf_mat_test)

    data_test = []
    label_test = []
    label_test_cat = []


    data_test, label_test, label_test_cat = initialize_data_frames2(test_image_directory, test_label_file)
    print(data_test.shape)
    print(label_test.shape)


    test_loss2, test_acc2 = model.evaluate(data_test, label_test_cat, verbose=2)
    print('Test Loss2: {}, Test Accuracy: {}'.format(test_loss2, test_acc2))
    label_pred_test2 = model.predict_classes(data_test)
    conf_mat_test2 = confusion_matrix(label_pred_test2, label_test)

    print('Confusion Matrix2:')
    print(conf_mat_test2)

    print('Done!')



