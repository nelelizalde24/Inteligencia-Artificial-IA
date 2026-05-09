import cv2 as cv
import numpy as np
 
cap = cv.VideoCapture('ramdon.mp4')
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

        rows, cols = img.shape[:2]
        M = cv.getRotationMatrix2D((cols/2, rows/2), 45, 1) # Rota 45 grados alrededor del centro de la imagen
        img_rotated = cv.warpAffine(img, M, (cols, rows))
        cv.imshow('video3', img_rotated)

        M = np.float32([[1, 0, 100], [0, 1, 50]])  # Desplaza 100px a derecha, 50px abajo
        img_translated = cv.warpAffine(img, M, (img.shape[1], img.shape[0]))
        cv.imshow('video4', img_translated)

        img_resized = cv.resize(img, (400, 400))  # Ya tienes esto comentado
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

img_flipped_h = cv.flip(img, 1)  # Horizontal
img_flipped_v = cv.flip(img, 0)  # Vertical