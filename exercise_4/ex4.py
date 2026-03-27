import cv2
import numpy as np
import random
import math

# loading the image and indexing
src = cv2.imread("images/test02.png", cv2.IMREAD_GRAYSCALE)
if src is None:
    print("Görüntü yüklenemedi!")
    exit()

_, binary = cv2.threshold(src, 128, 255, cv2.THRESH_BINARY)
num_labels, labels = cv2.connectedComponents(binary)

np.random.seed(42)
colors = np.random.randint(50, 255, size=(num_labels, 3), dtype=np.uint8)
colors[0] = [0, 0, 0]
colorized = colors[labels]

# lists to hold features and positions of objects
features = []   # to hold F1 and F2 values for each object
positions = []  # to hold centroid coordinates (cx, cy) for each object

# F1 and F2
for i in range(1, num_labels):
    obj_mask = np.uint8(labels == i) * 255
    M = cv2.moments(obj_mask)
    
    area = M['m00'] / 255.0
    if area == 0: continue
        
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
    
    features.append([F1, F2])
    positions.append((cx, cy))

features = np.array(features)

# 3. K-MEANS ALGORITHM
k = 3 # square , star and rectangle classes

# step 0 - randomly select k initial centroids from the features
random.seed(42) 
initial_indices = random.sample(range(len(features)), k)
centroids = features[initial_indices]

max_iterations = 100
final_clusters = [] 

for iteration in range(max_iterations):
    clusters = {j: [] for j in range(k)}
    cluster_indices = [] 
    
    # euclidean distance to assign each feature to the closest centroid
    for x in features:
        distances = [math.sqrt((x[0] - c[0])**2 + (x[1] - c[1])**2) for c in centroids]
        closest_centroid_index = distances.index(min(distances))
        
        clusters[closest_centroid_index].append(x)
        cluster_indices.append(closest_centroid_index)
        
    # updating centroids by calculating the mean of features in each cluster
    new_centroids = []
    for j in range(k):
        if len(clusters[j]) > 0:
            # O kümeye ait F1 ve F2'lerin ortalamasını al
            mean_F1 = sum(p[0] for p in clusters[j]) / len(clusters[j])
            mean_F2 = sum(p[1] for p in clusters[j]) / len(clusters[j])
            new_centroids.append([mean_F1, mean_F2])
        else:
            # stay in the center if no points assigned to this cluster
            new_centroids.append(centroids[j])
            
    new_centroids = np.array(new_centroids)
    
    # Step 4: If centroids do not move significantly (or at all), break the loop (convergence)
    if np.allclose(centroids, new_centroids, atol=1e-4):
        final_clusters = cluster_indices
        break
        
    centroids = new_centroids

# 4. SONUÇLARI GÖRSELLEŞTİRME
# Yönerge: Hangi centroid'in hangi objeyi temsil ettiğini bilmediğimiz için sınıflar sadece sayılardır (0, 1, 2) 
for idx, cluster_num in enumerate(final_clusters):
    cx, cy = positions[idx]
    text = f"Class {cluster_num}"
    cv2.putText(colorized, text, (cx - 20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 5, 255), 2)

cv2.imshow("K-Means Clustering", colorized)
cv2.waitKey(0)
cv2.destroyAllWindows()