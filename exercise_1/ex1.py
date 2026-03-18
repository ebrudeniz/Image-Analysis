import cv2
import numpy as np
src = cv2.imread("images/train.png", cv2.IMREAD_GRAYSCALE)

if src is None:
    print("Image Not Loaded!")
    exit()


# 2. Thresholding 
_, binary = cv2.threshold(src, 128, 255, cv2.THRESH_BINARY)

cv2.imshow("1 - Binary", binary)

# 3. Indexing 
# cv2.connectedComponents flood fill alg.
# num_labels: Total number of labels (objects + background)
# labels: same with the indexed matrix, where each pixel's value corresponds to its label (0 for background, 1 for first object, etc.)
num_labels, labels = cv2.connectedComponents(binary)

#Object count
print(f"Number of objects : {num_labels - 1}")


np.random.seed(42)
colors = np.random.randint(50, 255, size=(num_labels, 3), dtype=np.uint8)
colors[0] = [0, 0, 0]  # black for background

colorized = colors[labels]

cv2.imshow("2 - Indexed", colorized)

cv2.waitKey(0)
cv2.destroyAllWindows()