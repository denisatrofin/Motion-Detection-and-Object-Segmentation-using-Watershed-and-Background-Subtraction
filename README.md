# Motion-Detection-and-Object-Segmentation-using-Watershed-and-Background-Subtraction


# **Description**
This project performs motion detection and object segmentation in video files using background subtraction methods (MOG2 or KNN) and the Watershed algorithm. The pipeline includes preprocessing and morphological operations to remove noise and extract regions of interest, with contours and bounding boxes drawn around detected objects.

# **Features**
*Motion Detection*: Detects moving objects either through frame differencing or background subtraction (MOG2/KNN).

*Image Preprocessing*: Gaussian blur, thresholding, and morphological operations (opening, dilation) to reduce noise and highlight moving objects.

*Object Segmentation*: Watershed algorithm separates overlapping objects and detects precise boundaries.

*Bounding Boxes*: Draws bounding boxes around significant objects to visualize detected motion.

*Visualization*: Displays intermediate steps including foreground mask, thresholded image, opening, sure foreground, unknown regions, and final watershed result.

*Video Output*: Saves the processed video with detected objects and bounding boxes.

# **Requirements**
*Python*

*OpenCV*

*NumPy*

*Matplotlib* 
