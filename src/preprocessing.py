# Project for Machine Learning - ENEL 645 #
	# REZA HEDAYATI MAJDABADI #
	
	
from multiprocessing import Pool
import pandas as pd
import os
import glob
from PIL import Image
import xml.etree.ElementTree as ET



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


image_paths = glob.glob("{}/*.jpg".format(IMAGES_DEPO_PATH))

record_list = []
cropping_jobs = []
classlist = CLASS_LIST


def crop_image(record):
    
    new_image_name = "{}-{}.jpg".format(os.path.splitext(record[0])[0], record[2])
    image = Image.open("{}/{}".format(IMAGES_DEPO_PATH, record[0]))
    cropped_image = image.crop(record[3])
    cropped_image = cropped_image.resize((IMAGE_SIZE, IMAGE_SIZE))

    cropped_image.save("{}/{}".format(CROPPED_IMAGE_PATH, new_image_name))
    print(new_image_name, ' DONE ')


def append_to_csv(record):
    
    new_file_name = "{}-{}".format(os.path.splitext(record[0])[0], record[2])
    new_record = (new_file_name, record[1])
    record_list.append(new_record)


def preprocess(xml_file_name, image_path):

    xml_file_path = "{}/{}".format(ANNOTATION_PATH, xml_file_name)
    tree = ET.parse(xml_file_path)
    root = tree.getroot()
    sub_image_number = 1

    for member in root.findall('object'):
        if any(x in member.find('name').text for x in classlist):
            value = (root.find('filename').text
                     , member.find('name').text
                     , "{:03d}".format(sub_image_number)
                     , (int(member.find('bndbox')[0].text) - IMAGE_MARGIN_SIZE
                        , int(member.find('bndbox')[1].text) - IMAGE_MARGIN_SIZE
                        , int(member.find('bndbox')[2].text) + IMAGE_MARGIN_SIZE
                        , int(member.find('bndbox')[3].text) + IMAGE_MARGIN_SIZE))
            sub_image_number = sub_image_number + 1

            cropping_jobs.append(value)
            append_to_csv(value)


if __name__ == '__main__':

    for imagefile in image_paths:
        image_file_name = os.path.basename(imagefile)
        file_name = os.path.splitext(image_file_name)[0]
        corresponding_xml_file_name = "{}.xml".format(file_name)
        preprocess(corresponding_xml_file_name, imagefile)

    print(len(cropping_jobs))
    print(len(record_list))

    processing_pool = Pool(5)
    processing_pool.map(crop_image, cropping_jobs)

    column_name = ['image_name', 'class']
    xml_df = pd.DataFrame(record_list, columns=column_name)
    xml_df = xml_df.sort_values(by=['image_name'])

    xml_df.to_csv("{}/{}".format
                  (CROPPED_IMAGE_LABEL, CSV_FILE_NAME), index=False)
