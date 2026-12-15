#!/usr/bin/env python3
"""

CV heuristic algorithm: This is a heuristic algorithm which utilizes CV techniques in order
to count the number of red (primary target) & black (extra data) cubes based on dataset of picture.
Each picture combines some number of red cubes and some number of black cubes (noise * number of red
cubes). Each picture has a fixed lighting aspect, but differs in camera positions (top-view or side-view)
and the layout of cubes (clustered, stacked, or spread out). Every image has a predominantly
white background.

Our heurisitic algorithm mainly works as follows: Our algorithm is based on color detection, morphological operations, 
and geometric evidence to identify and count the cubes in the images.

Installation: python -m pip install opencv-python
"""

# Importing necessary packages to create our heuristic algorithm. For this algorith, we decided to use the
# OpenCV pipeline and NumPy library in order to process the images and count the number of cubes per image. 
from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np

# This is a class which stores the data for a single detected cube region/box in an image
# This means that the region can be a candidate for a cube, but this doesn't determine that it is a single cube yet. The
# region can be multiple cubes merged together
# Specifically, for each detected cube region, we'll store:
#   -color, 
#   -the bounding box of the region (comprised of top-left corner (x, y), its width and height (width and height gives overall size of the region)),
#   -the area of the region (in pixels),
#   -the number of lines detected in the region (geometric evidence of having a cube in the region with straight edges), and
#   -the number of corners detected in the region (geometric evidence of the cube's corners).
@dataclass
class Detection:
    """Fields to determine if a connected component (candidate region) is a cube."""

    color: str
    box: tuple[int, int, int, int]
    area: int
    lines: int
    corners: int

# This function takes in an original image and a bounding box (x, y, width, height) of a candidate cube region 
# (connected component) and determines whether or not this region in original image looks like a cube. It does this by determining
# the number of lines and corners detected in that region. We also return an edge-detected image of that region
# for verification. 
#
# This function uses the Canny edge detection algorithm to find edges in the region, and then uses the 
# Hough Line Transform to find straight lines in the edge-detected image. 
# It also counts the number of intersections of line segments to find corners in the region.
def geometric_evidence(image: np.ndarray, box: tuple[int, int, int, int]) -> tuple[int, int, np.ndarray]:
    """Find straight edges and line intersections inside an expanded candidate box."""

    # Creating the bounding box for the original image based on the candidate region (found from color mask) 
    # after adding some padding. Recall that our
    # image is stored as (height, width, channels) in OpenCV. After adding some padding, we need to make sure
    # that the bounding box doesn't go outside the image boundaries. We add a little padding in the first place because
    # the edges of the candidate region may be close or outside the bounding box, and we want to make sure we capture all the
    # cube edges.
    x, y, width, height = box
    padding = max(5, int(0.15 * max(width, height)))

    x0, y0 = max(x - padding, 0), max(y - padding, 0)
    x1, y1 = min(x + width + padding, image.shape[1]), min(y + height + padding, image.shape[0])

    # Convert the candidate region to grayscale and apply Canny edge detection to find edge pixels in the region. 
    # Recall that edge pixels are where the brightness changes sharply. NumPy
    # slices [rows, columns] which is why we slice the region in this order. We convert to grayscale because the
    # Canny edge detection algorithm works on single-channel images. We use the Canny edge detection algorithm to
    # then detect edge pixels for each region in our grayscale image. This will be while pixels while non-edge pixels
    # are black pixels
    grayscale_image = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    edges_image = cv2.Canny(grayscale_image, 45, 130)

    # After determining the edge pixels of the region in our original image, we'll use the Hough Line Transform. 
    # The Hough Line Transform will help us detect straight lines based on the edge pixels found by the Canny 
    # edge detection algorithm. We'll use OpenCV's probabilitic Hough Line Transform to find the straight lines formed
    # by edge pixels along with their endpoints. We'll use the minimum side length of the candidate box to determine
    # what's the minimum possible length of a line segment to be detected. This is because we want to detect lines that
    # are long enough to be considered as edges of a cube.
    min_lin_seg_len = max(12, int(0.22 * min(width, height)))
    found_lin_segs = cv2.HoughLinesP(edges_image, 1, np.pi / 180, threshold=12,
                            minLineLength=min_lin_seg_len, maxLineGap=max(6, min(width, height) // 8))
    
    # If our Hough Line Transform found line segments, we'll store the endpoints of each line segment in a list. 
    # Each line segment is represented by its endpoints (px, py) and (qx, qy). We'll reshape the found line segments 
    # to a 2D array where each row represents a line segment and has 4 values (px, py, qx, qy). Note that these endpoints
    # are relative to our box and not the entire original image. We'll convert the endpoints to float for more accurate
    # calculations later on.
    candidate_lines: list[tuple[float, float, float, float]] = []
    if found_lin_segs is not None:
        for line_seg in np.asarray(found_lin_segs).reshape(-1, 4):
            start_x, start_y, end_x, end_y = map(float, line_seg)
            candidate_lines.append((start_x, start_y, end_x, end_y))

    # Determining the number of corners in from the line segments found in our candidate region. The number of corners and
    # line segements will help us determine the number of cube(s) in our candidate region. We'll use the endpoints of the 
    # line segments to determine if they intersect with each other, and examine every pair of line segments to do so. 
    # If two line segments intersect, and they intersect at a place which falls on each line segment, 
    # then we know that they'll form a corner, and we'll increment the corner count. 
    corners = 0
    for i, (x1, y1, x2, y2) in enumerate(candidate_lines):
        first_seg_dir = (x2 - x1, y2 - y1)
        for x3, y3, x4, y4 in candidate_lines[i + 1:]:
            sec_st_rel_fir_st = (x3 - x1, y3 - y1)
            second_seg_dir = (x4 - x3, y4 - y3)
            parallel_measure = first_seg_dir[0] * second_seg_dir[1] - first_seg_dir[1] * second_seg_dir[0]
            if abs(parallel_measure) < 1e-6:
                continue

            horizontal_intersect = (sec_st_rel_fir_st[0] * second_seg_dir[1] - sec_st_rel_fir_st[1] * second_seg_dir[0]) / parallel_measure
            vertical_intersect = (sec_st_rel_fir_st[0] * first_seg_dir[1] - sec_st_rel_fir_st[1] * first_seg_dir[0]) / parallel_measure

            if 0 <= horizontal_intersect <= 1 and 0 <= vertical_intersect <= 1:
                corners += 1

    # Returning the number of lines, corners, and edges found in a candidate region. 
    # The number of lines and corners will help us determine if the candidate region is a cube or not.
    return len(candidate_lines), corners, edges_image


# This function uses color detection, morphological operations, and geometric evidence to count 
# the number of red and black cubes in the image. It takes in the original image, the minimum size area of our
# connected component to be considered a candidate cube region/box, the minimum saturation and value for the pixel
# to be considered a red pixel, the minimum value for the pixel to be considered a black pixel, the minimum size
# kernel to identify small gaps and holes which aren't candidate regions in the color mask, the minimum size kernel
# to identify small gaps and holes which are a part of a candidate region in the color mask, and whether or not we should
# use edge and corner detection in order to determine if a candidate region is a cube or not. We'll return the number
# of red and black cubes found in the image, a list of candidate cube regions, and the color masks for red and black
def count_cubes(image: np.ndarray, min_cube_area: int = 350,
                red_saturation: int = 70, red_value: int = 45,
                black_value: int = 90, close_gaps_size: int = 7,
                open_gaps_size: int = 3, use_geometry: bool = True) -> tuple[dict[str, int], list[Detection], dict[str, np.ndarray]]:
    """Return color counts, region detections, and edge-masks for inspection."""

    # If we don't have a valid image, we can't run our heuristic algorithm, so we return an error. 
    # We expect an (R, G, B) color image
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a BGR color image")
    
    # Applying a blur filter for each pixel examined around some n x n neighborhood of pixels in order to reduce noise and smooth
    # image values. We'll also convert the blurred image to HSV color space, and split the channels into hue, saturation, and value.
    # Using H, S, V values will help us identify red and black pixels in the image. 
    # We'll use the hue channel to identify red pixels, and the value channel to identify black pixels.
    blur_filter = cv2.medianBlur(image, 5)
    hsv = cv2.cvtColor(blur_filter, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)

    # Creating binary masks to detect which pixels are red and which are black in our original image.
    # We'll use the hue, saturation, and value channels to create these masks. If a pixel satisfies all three
    # requirements, then it will be colored a white pixel in the mask, otherwise it will be colored a black pixel in the mask.
    # We chose the following bounds for our H, S, and V values based on the HSV color space and the characteristics of red and black colors.
    red_threshold_pixel = (((hue <= 12) | (hue >= 170)) & (saturation >= red_saturation) & (value >= red_value)).astype(np.uint8) * 255
    black_threshold_pixel = ((value <= black_value) & (saturation <= 190)).astype(np.uint8) * 255

    # Applying a morphology operation on our binary masks in order to close small gaps on the black background of our mask and open small
    # gaps on the white regions of our mask (incorrect detections). Each morphology kernel size will have the same dimensions.
    # We'll also store a dictionary of the red and black mask for each image, as well as a list of candidate boxes which determine possible
    # cube regions in the image
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_gaps_size, close_gaps_size))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_gaps_size, open_gaps_size))
    masks = {}
    detected_boxes: list[Detection] = []

    # Going through each color mask (red and black) which we found (after applying it to all the pixels in the original image) 
    # and applying morphological operations to clean up the masks. 
    # We'll then use connected components analysis to find candidate cube regions in the cleaned up masks. 
    # For each candidate region, we'll check if it satisfies the minimum area requirement, and if it does, we'll check if 
    # it satisfies the geometric evidence requirement (if use_geometry is True). 
    for name, mask in (("red", red_threshold_pixel), ("black", black_threshold_pixel)):

        # Cleaning the mask by applying morphological operations to close small gaps (against black background)
        # and open small gaps (against white background) in the mask. Then, store it
        clean_close = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
        clean_open = cv2.morphologyEx(clean_close, cv2.MORPH_OPEN, open_kernel)
        masks[name] = clean_open

        # Finding connected components in the cleaned-up masks to identify candidate cube regions. We'll use a 
        # connectivity of 8 in order to examine all 8 neighboring pixels to determine which pixels are connected
        # to each other in order to form a candidate cube region. After determining the connectivity, we'll return
        # the number of connected components (number of possible cubes, excluding the background), which component
        # each pixel belongs to, and the statistics of each connected component (box, area, etc.). 
        num_conn_components, _, conn_component_info, _ = cv2.connectedComponentsWithStats(clean_open, connectivity=8)
        
        # Going through each connected component. Starting from 1 because 0 is the background which we'll ignore
        for idx in range(1, num_conn_components):

            # Extracting the bounding box and area of the connected component.
            # We'll check if the area of the connected component is less than the minimum area requirement, and if it is, we'll ignore it
            # as it is too small to be a cube
            x, y, w, h, area = map(int, conn_component_info[idx])
            if area < min_cube_area:
                continue

            # If a component reaches the image border, it is most likely not a cube and a false detection so we'll skip that connected
            # component
            if x == 0 or y == 0 or x + w >= image.shape[1] or y + h >= image.shape[0]:
                continue

            # Calculating how big the connected component is relative to its width and height. 
            # If the connected component is too stretched in one direction with respect to the other, it is most likely not a cube
            scale = max(w / max(h, 1), h / max(w, 1))
            if scale > 4.5:
                continue
            
            # If use_geometry is True, we'll check if the original image of the connected component has enough geometric evidence 
            # to be considered a cube.
            if use_geometry:
                curr_comp_lines, curr_comp_corners, _ = geometric_evidence(image, (x, y, w, h))
                
                # If we don't have at least two lines, then it is most likely not a cube as there's no way to create corners.
                # So we'll skip this connected component
                if curr_comp_lines < 2:
                    continue

                # A slightly stretched connected component can still be a candidate cube, but it needs the additional check of the corners
                # to determine if there's enough geometric evidence to still be considered a candidate cube
                if scale > 2.1 and curr_comp_corners < 2:
                    continue
                lines, corners = curr_comp_lines, curr_comp_corners
            else:

                # If we're not using geomerty properties, then we won't be counting lines and corners of the connected component
                lines, corners = 0, 0

            # If we're using geometry and the connected component is black (we're identifying black cubes) in the image, then we have a
            # separate check. This is because, shadows can form black components which could be mistaken as candidate black cubes
            if use_geometry and name == "black":

                # Check if the center of a black connected component lies within a red candidate box/region. If so, then we'll
                # discard it as it's a shadow
                center_x, center_y = x + (w / 2), y + (h / 2)
                within_red_box = False

                # Going through each red candidate box/region and checking if the center of the black connected component lies within it
                # We'll add some padding with respect to the largest dimension of the red candidate box to account for any small difference
                # between the red candidate box and the black connected component. Once we find a red candidate box which contains the
                # center of a black connected component, we'll break and not count this component, as it's not a true black cube candidate
                for red_detection in (detection for detection in detected_boxes if detection.color == "red"):
                    red_box_x, red_box_y, red_box_w, red_box_h = red_detection.box
                    red_box_padding = 0.08 * max(red_box_w, red_box_h)

                    if red_box_x - red_box_padding <= center_x <= red_box_x + red_box_w + red_box_padding and \
                        red_box_y - red_box_padding <= center_y <= red_box_y + red_box_h + red_box_padding:
                        
                        within_red_box = True
                        break

                if within_red_box:
                    continue
                    
            # Adds the candidate cube box to the list of detected boxes. 
            # We'll store the color, bounding box, area, number of lines, and number of corners of the region
            detected_boxes.append(Detection(name, (x, y, w, h), area, lines, corners))

    # After going through all the candidate cube regions, we'll check if we have at least 3 candidate regions of the same color.
    # If so, we'll calculate the median area of those candidate regions and filter out any candidate regions which have an area 
    # less than 20% of the median area. This is to identify and catch any potential outlier box areas which are too small to be
    # considered a candidate cube, effectively cleaning up our candidate detection boxes
    for color in ("red", "black"):
        same_color = [det.area for det in detected_boxes if det.color == color]
        if len(same_color) >= 3:
            lower_area_bound = 0.2 * float(np.median(same_color))
            detected_boxes = [det_box for det_box in detected_boxes if det_box.color != color or det_box.area >= lower_area_bound]

    # Determining the counts of red and black candidate boxes found in the image, by counting the number of candidate cube regions for each color
    candidate_box_counts = {c: sum(d.color == c for d in detected_boxes) for c in ("red", "black")}

    # Returning the counts of red and black candidates found in the image, the list of candidate cube regions, and the color masks for red and black
    return candidate_box_counts, detected_boxes, masks

# This is our main function which will run our cv cube counting heuristic algorithm.
def main() -> None:

    # Creating an argument parser to parse the command line arguments for our heuristic algorithm. This can work
    # for evaluating a single image but not a dataset
    arg_parse = argparse.ArgumentParser(description=__doc__)
    arg_parse.add_argument("image", type=Path)
    arg_parse.add_argument("--min-area", type=int, default=350)
    arg_parse.add_argument("--red-saturation", type=int, default=70)
    arg_parse.add_argument("--red-value", type=int, default=45)
    arg_parse.add_argument("--black-value", type=int, default=90)
    arg_parse.add_argument("--out", type=Path, help="Optional path to save annotated image")
    arg_parse.add_argument("--masks", type=Path, help="Optional directory to save masks")
    arg_parse.add_argument("--edges", type=Path, help="Optional directory to save edge crops for accepted candidates")
    input_args = arg_parse.parse_args()

    # OpenCV loads color images in BGR channel order, as expected by our count_cubes function
    image = cv2.imread(str(input_args.image))

    # If we couldn't convert the image, we'll return an error
    if image is None:
        arg_parse.error(f"could not read image: {input_args.image}")

    # Determining the number of red and black regions, the list of candidate cube regions, and the color masks for red and black cubes in 
    # the image
    counts, detections, masks = count_cubes(image, input_args.min_area, input_args.red_saturation, input_args.red_value, input_args.black_value)
    print(f"red cubes: {counts['red']}, black cubes: {counts['black']}, total: {sum(counts.values())}")
    
    # For each candidate cube region found in the image, we'll print out the color of the region, the bounding box dimensions, 
    # the area of the region, the number of lines detected in the region, and the number of corners detected in the region
    for d in detections:
        print(f"{d.color:5} box dimensions: {d.box}, box area: {d.area}, candidate lines: {d.lines}, candidate corners=: {d.corners}")
    
    # If we specific an output path, we'll draw rectangles around each candidate cube region found in the image and save the annotated 
    # image to the specified output path
    if input_args.out:

        # Draw one rectangle to visually see the bounded boxes for every kept connected component (candidate cube region) in the image
        visual = image.copy()
        for d in detections:

            # Getting candidate box dimensions in order to draw a visual rectangle around the candidate cube region in the image. 
            # Red candidate regions get a red rectangle, while black candidate regions get a blue rectangle. We'll also label the
            # color of the candidate region above the rectangle for easy identification. 
            x, y, w, h = d.box
            visual_box_color = (0, 0, 255) if d.color == "red" else (0, 0, 0)
            cv2.rectangle(visual, (x, y), (x + w, y + h), visual_box_color, 2)
            cv2.putText(visual, d.color, (x, max(y - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, .55, visual_box_color, 2)

        # Saving the annotated image with rectangles drawn around each candidate cube region to the specified output path
        cv2.imwrite(str(input_args.out), visual)
    
    # If we specify an output path for the masks, we'll save the red and black masks to the specified output path
    if input_args.masks:
        
        # We'll create an output directory (if needed/doesn't exist already) to save our masks for detecting the red and black cubes.
        # Each mask is white where that color's HSV rule matched and black elsewhere. We'll save each image's red mask as 
        # "red_mask.png" and the black mask as "black_mask.png" in the specified output path
        input_args.masks.mkdir(parents=True, exist_ok=True)
        for name, mask in masks.items():
            cv2.imwrite(str(input_args.masks / f"{name}_mask.png"), mask)
    
    # If we specify an output path for the edges, we'll save the edge-detected images (from the Canny Edge Detector) of each candidate 
    # cube region to the specified output path. 
    if input_args.edges:
        
        # We'll run the geometric_evidence() function on each candidate cube region to get the 
        # edge-detected image, and save it to the specified output path
        input_args.edges.mkdir(parents=True, exist_ok=True)
        for i, d in enumerate(detections):
            _, _, candidate_edges = geometric_evidence(image, d.box)
            cv2.imwrite(str(input_args.edges / f"{i:03d}_{d.color}_edges.png"), candidate_edges)

# Entry point to our program
if __name__ == "__main__":
    main()
