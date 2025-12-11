import os

import cv2
import numpy as np

IMAGES_PATH = "images"
RESULTS_PATH = "results"

def apply_preprocessing(img):
    img = img[412:412+313, :]

    img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    h, s, v = cv2.split(img)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    v = clahe.apply(v)

    v = cv2.GaussianBlur(v, (5, 5), 0)

    img = cv2.merge((h, s, v))

    return img

def main():
    base_img = os.path.join(IMAGES_PATH, '1660021200.jpg')
    base_img = cv2.imread(base_img)
    base_img = apply_preprocessing(base_img)
    _, _, base_v = cv2.split(base_img)

    images_paths = os.listdir(IMAGES_PATH)
    images = [
        cv2.imread(os.path.join(IMAGES_PATH, image))
        for image in images_paths
        if image != '1660021200.jpg'
    ]

    images = [
        apply_preprocessing(img)
        for img in images
    ]

    for img in images:
        _, _, v = cv2.split(img)
        diff = cv2.absdiff(v, base_v)

        cv2.imshow("", diff)
        cv2.waitKey(0)

        _, mask = cv2.threshold(diff, 70, 255, cv2.THRESH_BINARY)

        cv2.imshow("", mask)
        cv2.waitKey(0)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, (5, 5))
        cv2.imshow("", mask)
        cv2.waitKey(0)

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, (5, 5))
        cv2.imshow("", mask)
        cv2.waitKey(0)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        people_points = []
        min_area = 50
        for c in contours:
            if cv2.contourArea(c) > min_area:
                M = cv2.moments(c)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    people_points.append((cx, cy))

        for pt in people_points:
            cv2.circle(img, pt, 3, (0, 0, 255), -1)  # punto rojo

        print(f"Personas detectadas (aprox.): {len(people_points)}")

        cv2.imshow("", img)
        cv2.waitKey(0)



if __name__ == "__main__":
    main()