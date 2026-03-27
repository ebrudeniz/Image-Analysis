import cv2
import numpy as np
import math

# training part 
train_src = cv2.imread("images/train.png", cv2.IMREAD_GRAYSCALE)
if train_src is None:
    print("Training image (train.png) could not be loaded!")
    exit()

_, train_binary = cv2.threshold(train_src, 128, 255, cv2.THRESH_BINARY)
train_num_labels, train_labels = cv2.connectedComponents(train_binary)

# lists to hold features and positions of training objects
train_features = []   
train_positions = []  
square_features = []
star_features = []
rectangle_features = []

for i in range(1, train_num_labels):
    obj_mask = np.uint8(train_labels == i) * 255
    M = cv2.moments(obj_mask)
    area = M['m00'] / 255.0
    if area == 0: continue
        
    contours, _ = cv2.findContours(obj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circumference = cv2.arcLength(contours[0], True) if contours else 0.0

    F1 = (circumference ** 2) / (100.0 * area)

    mu20, mu02, mu11 = M['mu20'] / 255.0, M['mu02'] / 255.0, M['mu11'] / 255.0
    part1 = 0.5 * (mu20 + mu02)
    part2 = 0.5 * np.sqrt(4 * (mu11 ** 2) + (mu20 - mu02) ** 2)
    mu_max, mu_min = part1 + part2, part1 - part2
    F2 = mu_min / mu_max if mu_max != 0 else 0.0


    if F1 < 0.20:
        square_features.append([F1, F2])
    elif F1 > 0.80:
        star_features.append([F1, F2])
    else:
        rectangle_features.append([F1, F2])

etalons = {
    "Square": np.mean(square_features, axis=0),
    "Star": np.mean(star_features, axis=0),
    "Rectangle": np.mean(rectangle_features, axis=0)
}

for k, v in etalons.items():
    print(f"{k}: F1={v[0]:.4f}, F2={v[1]:.4f}")


# testing part

test_src = cv2.imread("images/test02.png", cv2.IMREAD_GRAYSCALE)
if test_src is None:
    print("Test image not found!")
    exit()

_, test_binary = cv2.threshold(test_src, 128, 255, cv2.THRESH_BINARY)
test_num_labels, test_labels = cv2.connectedComponents(test_binary)

np.random.seed(42)
colors = np.random.randint(50, 255, size=(test_num_labels, 3), dtype=np.uint8)
colors[0] = [0, 0, 0]
colorized = colors[test_labels]

for i in range(1, test_num_labels):
    obj_mask = np.uint8(test_labels == i) * 255
    M = cv2.moments(obj_mask)
    
    area = M['m00'] / 255.0
    if area == 0:
        continue
        
    cx = int(M['m10'] / M['m00'])
    cy = int(M['m01'] / M['m00'])

    contours, _ = cv2.findContours(obj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circumference = cv2.arcLength(contours[0], True) if contours else 0.0

    F1 = (circumference ** 2) / (100.0 * area)

    mu20 = M['mu20'] / 255.0
    mu02 = M['mu02'] / 255.0
    mu11 = M['mu11'] / 255.0
    
    part1 = 0.5 * (mu20 + mu02)
    part2 = 0.5 * np.sqrt(4 * (mu11 ** 2) + (mu20 - mu02) ** 2)
    
    mu_max = part1 + part2
    mu_min = part1 - part2
    
    F2 = mu_min / mu_max if mu_max != 0 else 0.0
    
    unknown_features = np.array([F1, F2])

    # classification based on minimum distance to etalons   
    
    min_distance = float('inf') 
    assigned_class = "Unknown"

    for class_name, etalon_coords in etalons.items():
        # Euclidean distance 
        e_F1 = etalon_coords[0]
        e_F2 = etalon_coords[1]
        
        distance = math.sqrt((F1 - e_F1)**2 + (F2 - e_F2)**2)
        
        # updating assigned class
        if distance < min_distance:
            min_distance = distance
            assigned_class = class_name

    print(f"Object {i} -> F1: {F1:.3f}, F2: {F2:.3f} | Class: {assigned_class}")
    cv2.putText(colorized, assigned_class, (cx - 20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (5, 5, 255), 2)

cv2.imshow("Classification Result", colorized)
cv2.waitKey(0)
cv2.destroyAllWindows()