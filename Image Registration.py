# -*- coding: utf-8 -*-
"""
Created on Fri Jun 20 14:40:37 2025

@author: tsatt
"""

import cv2
import numpy as np

img=cv2.imread(r"C:\Users\tsatt\OneDrive\Desktop\My Doucments\80 kb pic.jpg",cv2.IMREAD_GRAYSCALE)
img=cv2.resize(img, (500,500))
#Initiate ORB_Create ORB

orb= cv2.ORB_create(400);

kp, des = orb.detectAndCompute(img, None)

img1 = cv2.drawKeypoints(img, kp, None, flags=0)

cv2.imshow("Result",img1)
cv2.waitKey(0)
cv2.destroyAllWindows()

