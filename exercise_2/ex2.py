import cv2
import numpy as np

src = cv2.imread("images/train.png", cv2.IMREAD_GRAYSCALE)
if src is None:
    print("Image Not Loaded!")
    exit()

_, binary = cv2.threshold(src, 128, 255, cv2.THRESH_BINARY)

# indexing
num_labels, labels = cv2.connectedComponents(binary)

# colorization
np.random.seed(42)
colors = np.random.randint(50, 255, size=(num_labels, 3), dtype=np.uint8)
colors[0] = [0, 0, 0]  # black for background
colorized = colors[labels]

features_dict = {}


for i in range(1, num_labels): # start from 1 to skip background
    
    # Isolate the current object: Create a mask where only object 'i' is 255, rest is 0
    obj_mask = np.uint8(labels == i) * 255
    
    # to find centroids , areas and circumferences we can use moments and contours
    M = cv2.moments(obj_mask)
    
    # Area is m00. (We divide by 255 because our mask uses 255 instead of 1)
    area = M['m00'] / 255.0
    
    # Centroid (Center of mass) 
    if M['m00'] != 0:
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
    else:
        cx, cy = 0, 0
        

    # cv2.findContours finds the boundary pixels of the object
    # RETR_EXTERNAL → just external contours 
    # cHAIN_APPROX_SIMPLE → compresses horizontal, vertical, and diagonal segments and leaves only their end points. 
    contours, _ = cv2.findContours(obj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # cv2.arcLength calculates the length of that boundary
        circumference = cv2.arcLength(contours[0], True)
    else:
        circumference = 0.0

    # CALCULATING F1 and F2
    
    # F1: Circumference squared divided by 100 * Area
    if area > 0:
        F1 = (circumference ** 2) / (100.0 * area)
    else:
        F1 = 0.0

    # F2: We need the Central Moments (mu20, mu02, mu11)
    # We divide by 255 because our mask uses 255 instead of 1 for object pixels
    mu20 = M['mu20'] / 255.0
    mu02 = M['mu02'] / 255.0                
    mu11 = M['mu11'] / 255.0
    
    # splitted into parts for clarity
    part1 = 0.5 * (mu20 + mu02)
    part2 = 0.5 * np.sqrt(4 * (mu11 ** 2) + (mu20 - mu02) ** 2)
    
    mu_max = part1 + part2
    mu_min = part1 - part2
    
    # F2: mu_min / mu_max
    if mu_max != 0:
        F2 = mu_min / mu_max
    else:
        F2 = 0.0
    
    
    features_dict[i] = {"F1": F1, "F2": F2}
    print(f"Object {i} -> Area: {area}, F1: {F1:.4f}, F2: {F2:.4f}")
        

    text_area = f"{i}: {area:.2f}"
    text_circ = f"{i}: {int(circumference)}"
    

    cv2.putText(colorized, text_area, (cx - 30, cy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(colorized, text_circ, (cx - 30, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)


cv2.imshow("Area and Circumference", colorized)
cv2.waitKey(0)
cv2.destroyAllWindows()



""" F1(Compactness) = it divides the squared circumference by the area, the size cancels out!
 A big square and a small square will have almost the exact same F1 value. """

"""F2(Elongation) = it uses the central moments to measure how elongated the shape is."""