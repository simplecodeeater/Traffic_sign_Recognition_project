import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import numpy as np
from utils.labels import labels


def plot_class_distribution(trainDf, testDf):

    fig, axs = plt.subplots(1, 2, figsize=(25, 6))

    sns.countplot(
        x=trainDf.ClassId,
        hue=trainDf.ClassId,
        ax=axs[0],
        palette="Set1",
        legend=False
    )

    sns.countplot(
        x=testDf.ClassId,
        hue=testDf.ClassId,
        ax=axs[1],
        palette="Set2",
        legend=False
    )

    axs[0].set_title("Train Class Distribution")
    axs[1].set_title("Test Class Distribution")

    plt.show()


def visualize_classes(metaDf):

    rows = 6
    cols = 8

    fig, axs = plt.subplots(rows, cols, figsize=(25, 12))

    metaDf = metaDf.sort_values(by=['ClassId'])

    idx = 0

    for i in range(rows):
        for j in range(cols):

            if idx > 42:
                break

            img = cv2.imread(
                metaDf["Path"].tolist()[idx],
                cv2.IMREAD_UNCHANGED
            )

            if img.shape[2] == 4:
                img[np.where(img[:, :, 3] == 0)] = [255, 255, 255, 255]

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            img = cv2.resize(img, (60, 60))

            axs[i, j].imshow(img)

            axs[i, j].set_title(
                labels[int(metaDf["ClassId"].tolist()[idx])]
            )

            axs[i, j].axis('off')

            idx += 1

    plt.show()


def visualize_training_images(trainDf):

    rows = 10
    cols = 10

    fig, axs = plt.subplots(rows, cols, figsize=(25, 12))

    idx = 0

    for i in range(rows):
        for j in range(cols):

            path = trainDf["Path"].tolist()[idx]

            img = cv2.imread(path)

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            img = cv2.resize(img, (60, 60))

            axs[i, j].imshow(img)

            axs[i, j].set_title(
                labels[int(trainDf["ClassId"].tolist()[idx])]
            )

            axs[i, j].axis('off')

            idx += 1

    plt.show()