import cv2
import numpy as np
import os
import shutil

#### Параметры

BASE_PATH = r'drop_files_here' #папка с файлами

DOVOROT_PODVOROT = True # автоповорот True/False
PADDING = 45   # Запас по краям при обрезке (лучше оставить как есть)

#параметры для автоповорота
GAUSSIAN_BLUR_KERNEL = (7, 7)
MORPH_KERNEL_SIZE = (25, 50)

# Параметры обрезки (порог для обрезки - больше - для более светлых)
TOP_CROP_THRESHOLD = 40
BOTTOM_CROP_THRESHOLD = 30
LEFT_CROP_THRESHOLD = 30
RIGHT_CROP_THRESHOLD = 30

# Параметры для обрезки краев (предварительно, срезать полосы и объекты на % (например светлую полосу сверху на всех сканах)
TOP_CROP_PERCENT = 0
BOTTOM_CROP_PERCENT = 0
LEFT_CROP_PERCENT = 0
RIGHT_CROP_PERCENT = 0

# доп параметры для доп предварительной обрезки (пропуск первых _ px сверху при поиске границы)
TOP_CROP_START = 1
LEFT_CROP_START = 1


# Создание папки назначения (можно выбрать  папку - создастся папка копий рядом со скриптом. лучше сразу скопировать в нее и оставить путь),
# если кириллица в имени папки opencv поругается
dst = os.path.split(BASE_PATH)[-1]
if not os.path.exists(dst):
    shutil.copytree(BASE_PATH, dst)

#_____________________________________

def pre_crop_edges(img):
    height, width = img.shape[:2]
    top_crop = int(height * TOP_CROP_PERCENT / 100)
    bottom_crop = int(height * BOTTOM_CROP_PERCENT / 100)
    left_crop = int(width * LEFT_CROP_PERCENT / 100)
    right_crop = int(width * RIGHT_CROP_PERCENT / 100)
    img = img[top_crop:height - bottom_crop, left_crop:width - right_crop]
    return img


def rotate_crop(file):
    img = cv2.imread(file)
    # Предварительная обрезка краев
    img = pre_crop_edges(img)
    if DOVOROT_PODVOROT:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurry = cv2.GaussianBlur(gray, GAUSSIAN_BLUR_KERNEL, 0)
        thresh = cv2.adaptiveThreshold(blurry, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 10)
        kernel = np.ones(MORPH_KERNEL_SIZE, np.uint8)
        morphed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        cnts, _ = cv2.findContours(morphed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
        mask = np.zeros_like(img)
        cv2.drawContours(mask, [cnts[0]], -1, (255, 255, 255), thickness=cv2.FILLED)
        rect = cv2.minAreaRect(cnts[0])
        angle = rect[-1]

        # Корректируем угол
        if angle < -45:
            angle += 90
        if angle > 45:
            angle += 270

        (h, w) = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)

        rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(0, 0, 0))
        img = rotated


    gray_ = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    height, width = gray_.shape

    #  режем!
    top = TOP_CROP_START
    while top < height - 1 and cv2.mean(gray_[top])[0] < TOP_CROP_THRESHOLD:
        top += 1

    bottom = height - 1
    while bottom > 0 and cv2.mean(gray_[bottom])[0] < BOTTOM_CROP_THRESHOLD:
        bottom -= 1

    left = LEFT_CROP_START
    while left < width - 1 and cv2.mean(gray_[:, left])[0] < LEFT_CROP_THRESHOLD:
        left += 1

    right = width - 1
    while right > 0 and cv2.mean(gray_[:, right])[0] < RIGHT_CROP_THRESHOLD:
        right -= 1

    # запас по краям
    top = max(top - PADDING, 0)
    bottom = min(bottom + PADDING, height - 1)
    left = max(left - PADDING, 0)
    right = min(right + PADDING, width - 1)

    cropped = img[top:bottom, left:right]

    # сохраняем
    try:
        cv2.imwrite(file, cropped)
        print(f"Сохранено: {file}")
    except cv2.error:
        print(f'Не удалось обработать файл {file}')



for f in os.listdir(dst):
    file = os.path.join(dst, f)
    if f != 'Thumbs.db':
        rotate_crop(file)


# параметры по умолчанию
# BASE_PATH = r'drop_files_here' #папка с файлами
#
# DOVOROT_PODVOROT = True # автоповорот True/False
# PADDING = 45   # Запас по краям при обрезке (лучше оставить как есть)
#
# #параметры для автоповорота
# GAUSSIAN_BLUR_KERNEL = (7, 7)
# MORPH_KERNEL_SIZE = (25, 50)
#
# # Параметры обрезки (порог для обрезки - больше - для более светлых)
# TOP_CROP_THRESHOLD = 40
# BOTTOM_CROP_THRESHOLD = 30
# LEFT_CROP_THRESHOLD = 50
# RIGHT_CROP_THRESHOLD = 20
#
# # Параметры для обрезки краев (предварительно, срезать полосы и объекты на % (например светлую полосу сверху на всех сканах)
# TOP_CROP_PERCENT = 1
# BOTTOM_CROP_PERCENT = 0
# LEFT_CROP_PERCENT = 0
# RIGHT_CROP_PERCENT = 0
#
# # доп параметры для доп предварительной обрезки (пропуск первых _ px сверху при поиске границы)
# TOP_CROP_START = 0
# LEFT_CROP_START = 0
