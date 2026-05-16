import os
import numpy as np
import pandas as pd
from PIL import Image

dataset_dir = r'C:/Users/karan/Documents/Python Projects/Traffic-sign recognition/Data set'

def load_csv_files():

    metaDf = pd.read_csv(os.path.join(dataset_dir, 'Meta.csv'))
    trainDf = pd.read_csv(os.path.join(dataset_dir, 'Train.csv'))
    testDf = pd.read_csv(os.path.join(dataset_dir, 'Test.csv'))

    trainDf['Path'] = trainDf['Path'].apply(
        lambda x: os.path.join(dataset_dir, x)
    )

    testDf['Path'] = testDf['Path'].apply(
        lambda x: os.path.join(dataset_dir, x)
    )

    metaDf['Path'] = metaDf['Path'].apply(
        lambda x: os.path.join(dataset_dir, x)
    )

    return metaDf, trainDf, testDf


def load_training_data(classes=43):

    data = []
    labels = []

    for i in range(classes):

        path = os.path.join(dataset_dir, 'Train', str(i))

        images = os.listdir(path)

        for img_name in images:

            try:
                image = Image.open(os.path.join(path, img_name))

                image = image.resize((30, 30))

                image = np.array(image)

                data.append(image)

                labels.append(i)

            except Exception as e:
                print("Error loading image:", e)

    data = np.array(data)
    labels = np.array(labels)

    return data, labels