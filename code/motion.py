import cv2
import numpy as np

# 1. Load the original image
img = cv2.imread('image.png')
rows, cols, _ = img.shape

# 2. CREATE SYNTHETIC MOTION (Frame t)
# We shift the image 5 pixels right and 2 pixels down
M = np.float32([[1, 0, 5], [0, 1, 2]])
img_t = cv2.warpAffine(img, M, (cols, rows))

# 3. PIPELINE PARAMETERS
MOTION_RESIZE = 0.15
orig_size = (cols, rows)
target_size = (int(cols * MOTION_RESIZE), int(rows * MOTION_RESIZE))

# 4. PROCESSING (96x72 Logic)
gray_t_minus_1 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray_t = cv2.cvtColor(img_t, cv2.COLOR_BGR2GRAY)

# Resize to 96x72 equivalent
small_a = cv2.resize(gray_t_minus_1, target_size)
small_b = cv2.resize(gray_t, target_size)

# Gaussian Blur
blur_a = cv2.GaussianBlur(small_a, (5, 5), 0)
blur_b = cv2.GaussianBlur(small_b, (5, 5), 0)

# Difference and Threshold
diff_small = cv2.absdiff(blur_a, blur_b)
_, mask_small = cv2.threshold(diff_small, 20, 255, cv2.THRESH_BINARY)

# 5. UPSCALE FOR REPORT
diff_res = cv2.resize(diff_small, orig_size, interpolation=cv2.INTER_LINEAR)
mask_res = cv2.resize(mask_small, orig_size, interpolation=cv2.INTER_NEAREST)

# 6. ASSEMBLE MINIPAGE
diff_bgr = cv2.cvtColor(diff_res, cv2.COLOR_GRAY2BGR)
mask_bgr = cv2.cvtColor(mask_res, cv2.COLOR_GRAY2BGR)

# Add Labels
cv2.putText(img, "Frame (t-1)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
cv2.putText(img_t, "Frame (t) [Shifted]", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
cv2.putText(diff_bgr, "Motion Residual", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
cv2.putText(mask_bgr, "Threshold Mask", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

top = np.hstack((img, img_t))
bottom = np.hstack((diff_bgr, mask_bgr))
final_report = np.vstack((top, bottom))

cv2.imwrite('cameraman_motion_report.jpg', final_report)
cv2.imshow('Cameraman Pipeline', final_report)
cv2.waitKey(0)