import cv2
import numpy as np

img = cv2.imread(r"C:\Users\welcome\Open_CV\Char1.jpg")
img = cv2.resize(img, (500, 500))

original = img

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

sepia_filter = np.array([[0.272, 0.534, 0.131],
                         [0.349, 0.686, 0.168],
                         [0.393, 0.769, 0.189]])
sepia = cv2.transform(img, sepia_filter)
sepia = np.clip(sepia, 0, 255).astype(np.uint8)

inverted = cv2.bitwise_not(img)

gray2, sketch = cv2.pencilSketch(img, sigma_s=60, sigma_r=0.07, shade_factor=0.05)

cartoon = cv2.stylization(img, sigma_s=150, sigma_r=0.25)

original = cv2.resize(original, (500, 500))
gray_bgr = cv2.resize(gray_bgr, (400, 500))
sepia = cv2.resize(sepia, (300, 500))
inverted = cv2.resize(inverted, (300, 500))
sketch = cv2.resize(sketch, (400, 500))
cartoon = cv2.resize(cartoon, (300, 500))

row1 = np.hstack((original, sepia, cartoon))
row2 = np.hstack((gray_bgr, inverted, sketch))
final = np.vstack((row1, row2))

cv2.imshow("Filter Comparison", final)
cv2.waitKey(0)
cv2.destroyAllWindows()
