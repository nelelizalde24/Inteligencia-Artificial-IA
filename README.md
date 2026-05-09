

//Importar OpenCV, un video y correr el videio y averiguar las transformaciones geometrica

import cv2 as cv
import numpy as np
 
cap = cv.VideoCapture('/home/likcos/Vídeos/rana.mp4')
i=0
while(True):
    ret, img = cap.read()
    if ret:
        #cv.imshow('video', img)
        #img2 = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        #cv.imshow('video2', img2)
        #img3 = cv.resize(img, (400, 400), interpolation=cv.INTER_CUBIC)
        #cv.imshow('video3', img3)
        cv.rectangle(img, (100, 100), (600, 600), (0,255,0), 5)
        img2 = img[100:600, 100:600]
        cv.imshow('video', img)
        cv.imshow('video2', img2)

        #img2 = cv.cvtColor(img, cv.COLOR_BGR2HSV)
        #cv.imshow('video1', img2)
        #cv.imwrite('/home/likcos/caras/cara'+str(i)+'.jpg', img)
        i+=1
        k =cv.waitKey(1) & 0xFF
        if k == 27 :
	    break
    else:
        break
cap.release()
cv.destroyAllWindows()