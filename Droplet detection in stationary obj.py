# -*- coding: utf-8 -*-
"""
Created on Wed May 28 13:38:42 2025

@author: tsatt
"""

import cv2
import numpy as np

# Read image
img = cv2.imread(r"C:\Users\tsatt\OneDrive\Desktop\0_CMC0.5Sal35glgl_Slice1041.jpg")  # Update your path

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Reduce noise
# Apply a soft Gaussian blur to reduce noise
blurred = cv2.GaussianBlur(gray, (7, 7), 1.5)

# Hough Circle Detection
circles = cv2.HoughCircles(blurred,
                           cv2.HOUGH_GRADIENT,
                           dp=1.2,
                           minDist=12,
                           param1=240,       #detects circles with less visibility 
                           param2=20,       # Lowered for sensitivity
                           minRadius=10,     # Adjust depending on droplet size
                           maxRadius=16)

# Draw detected circles
output = img.copy()
if circles is not None:
    circles = np.uint16(np.around(circles)) 
    for a, b, r in circles[0, :]:
        cv2.circle(output, (a, b), r, (0, 255, 0), 2)
        cv2.circle(output, (a, b), 2, (0, 0, 255), 3)

# Save the output image
cv2.imwrite(r"C:\Users\tsatt\OneDrive\Desktop\results folder\imgo00099.png", output)

# Optionally if you want to display the picture
# cv2.imshow("Droplet Detection", output)
# cv2.waitKey(0)
# cv2.destroyAllWindows()



