import cv2
import numpy as np
import argparse
import sys
import os
import re


# Get the absolute path to the directory containing the module
module_path = os.path.abspath("../FL_lib")

# Add it to the Python search path
if module_path not in sys.path:
    # print(f"Adding path {module_path} to sys.path")
    sys.path.append(module_path)
    
# from pre_proc_image import pre_process_image
from fl_types import J_Piece, P_Info, Jigsaw
from find_rotation import find_rotation
from fl_core import rotate_line, show_image, get_bounding_box_from_lines, rotate_point, draw_poly
from fl_core import rotate_and_transform_point, draw_triangle, read_image
from get_piece_info import get_piece_info
from fl_remove_background import fl_remove_background
from fl_pad_and_scale import fl_pad_and_scale
from find_triangles import find_triangles_from_corners
from process_piece import process_piece
from solve_puzzle import solve_puzzle
from find_piece_outlines import find_piece_outlines

def main():
    parser = argparse.ArgumentParser(description="Piece Project CLI")
    parser.add_argument("-p", "--picture", help="Path to an image file to display", type=str)
    parser.add_argument("-t", "--type", help="Type of image: normal = one or more jigsaw pieces. reverse = the reverse side of the pieces (typically blank). Default is normal", choices=["normal", "reverse"], default="normal")
    parser.add_argument("-e", "--edges", help="Convert image specified by -p to an image of just edges, and save it to specified file.", type=str)
    parser.add_argument("-d", "--debug", action="store_true", help="Enable debug mode with verbose output")
    parser.add_argument("-s", "--size", help="Specify jigsaw size in pieces: WxH. Default 6x6", type=str, default='6x6')
    parser.add_argument("-o", "--ordered", action="store_true", help="Order pieces from top left to bottom right")
    parser.add_argument("-x", "--experimental", action="store_true", help="Let's experiment!")

    args = parser.parse_args()

    if args.experimental:
        print("Experimental mode enabled.")
        pieces = find_piece_outlines(args.picture, debug=args.debug)
        for p in pieces:
            show_image(p, str="Piece", scale=1.0, wait_for_key=True)
        print(f"Found {len(pieces)} pieces.")
        sys.exit(0)


    if args.picture:
        print(f"Picture path is {args.picture}")
        image, alpha = read_image(args.picture)

        jigsaw = Jigsaw()
        size_r = re.split(r'x', args.size, maxsplit=1, flags=re.IGNORECASE)
        if size_r: # size_r[0] is width, size_r[1] is height
            jigsaw.set_dim(int(size_r[0]), int(size_r[1]))
        else:
            print("Error - jigsaw dimensions must be set using -s WxH.")
            exit(1)

        # Scale it so we have at least <pix_per_piece> pixels per side per piece.
        pix_per_piece = 300
        x_pix_min = pix_per_piece * jigsaw.dim[0] 
        y_pix_min = pix_per_piece * jigsaw.dim[1]
        x_scale = x_pix_min / image.shape[1]
        y_scale = y_pix_min / image.shape[0]
        scale_factor = max(x_scale, y_scale)
        # print(f"xscale: {x_scale}   y_scale: {y_scale}. Chosen = {scale_factor}")
        if abs(scale_factor - 1.0) > 0.1:
            resized_image = cv2.resize(image, (0, 0), fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)
            print(f"Loaded image from {args.picture} with original size {image.shape[1]}x{image.shape[0]}, resized to {resized_image.shape[1]}x{resized_image.shape[0]} for processing.")
        else:
            resized_image = image.copy()

        # # Clean up image to make it easier to analyze a jigsaw piece.
        # pre_processed_image = fl_remove_background(resized_image, debug=args.debug, image_type=args.type)
        # show_image(pre_processed_image, str="Pre-processed (scaled)", max_side=1000, wait_for_key=True)

        # # Find basic info on each piece in the image using the get_piece_info function.
        # piece_info: list [P_Info] = get_piece_info(pre_processed_image)

        # Analyze the main image using cv2.findContours to extract an outline image for each piece,
        # as well as some basic piece info.
        pieces = find_piece_outlines(resized_image, alpha=alpha)
        pieces = jigsaw.set_order(pieces)

        print(f"Detected {len(pieces)} piece(s) in the image.")

        # pieces_img = pre_processed_image.copy()

        # for each piece, we want to find the edges and lines and corners.
        for piece in pieces:
            info = piece.info
            idx = info.id
            if idx is None: continue
            # if idx != 14: continue

            # print(f"\nProcessing Piece number {info.id+1} of {len(pieces)} (ID is {info.id} ): Bounding Box = {info.box}, Centroid = {info.centroid}, Area = {info.area}")

            # process_piece does the heavy lifting to analyze each piece and extract detailed information
            # such as edge types, lines, and corner points.

            ok = process_piece(piece, resized_image, debug=args.debug)
            if not ok:
                print(f"Processing of piece {info.id} failed. Skipping this piece.")
                sys.exit()

            # print(f"Processed piece {idx}: {str(piece.info.piece_type)} Edges: {piece.print_edges()}")
            # if idx == 14: sys.exit(1)

            triangles = piece.rot['triangles']
            rotation_angle_rad = piece.rot['rotation_angle_rad']
            inverse_transform_fn = piece.orig['inverse_transform_fn']
            cx,cy = piece.orig['rot_center']
            corners = piece.rot['corners']
            tab_keep_outs = piece.rot['tab_keep_outs']
            blank_keep_outs = piece.rot['blank_keep_outs']
            corners = piece.rot['corners']

            # display triangles on orig image
            for p_tri in triangles:
                orig_tri_pts = [ rotate_and_transform_point(pts3, (cx,cy), -rotation_angle_rad, inverse_transform_fn) for pts3 in p_tri.points ]
                if len(p_tri.points) == 3:
                    draw_triangle(resized_image, orig_tri_pts, color=(255,255,0), thickness=2)
                else:
                    assert len(p_tri.points)==2
                    cv2.line(resized_image, (int(orig_tri_pts[0][0]), int(orig_tri_pts[0][1])), (int(orig_tri_pts[1][0]), int(orig_tri_pts[1][1])), color=(30,30,30), thickness=4)

            unrotated_corner_points = []
            for row in corners:
                unrotated_row = []
                for corner in row:
                    if corner:
                        _, point, _ = corner
                        unrotated_point = rotate_point(point, (cx, cy), -rotation_angle_rad)
                        pt_in_orig = inverse_transform_fn(map(int, unrotated_point))
                        unrotated_row.append( (int(pt_in_orig[0]), int(pt_in_orig[1])) )
                    else:
                        unrotated_row.append(False)
                unrotated_corner_points.append(unrotated_row)

            # Also add corners to the original image.
            for corner_point in [ col for row in unrotated_corner_points for col in row if col]:
                cv2.circle(resized_image, corner_point, 10, (0, 0, 255), -1)

            # Also add tabs and blank keep outs to original image
            for ix, bbox in enumerate(tab_keep_outs + blank_keep_outs):
                tl_bbox, br_bbox = bbox
                tr_bbox = (br_bbox[0], tl_bbox[1])
                bl_bbox = (tl_bbox[0], br_bbox[1])
                pts = [tl_bbox, br_bbox, tr_bbox, bl_bbox]
                orig_pts = [ rotate_and_transform_point(pt, (cx,cy), -rotation_angle_rad, inverse_transform_fn) for pt in pts ]
                color = (250,0,0) if ix < len(tab_keep_outs) else (0,250,0)
                draw_poly(resized_image, orig_pts, color=color, thickness=4)
        
            # Put number on piece
            cv2.putText(resized_image, f"{idx}", (info.centroid[0] - 20, info.centroid[1] + 20) , cv2.FONT_HERSHEY_SIMPLEX, 3.0, (50, 50, 50), 5)

            # Show centroid
            cv2.circle(img=resized_image, center=info.centroid, radius=5, color=(200,30,30), thickness = 6)

        # show_image(resized_image, "Orig with corners.", max_side=1500, wait_for_key=True)

        jigsaw.unplaced = pieces

        res = solve_puzzle(jigsaw)

        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("Piece Project Initialized")
        print(f"OpenCV version: {cv2.__version__}")
        print(f"NumPy version: {np.__version__}")

if __name__ == "__main__":
    main()

# Single corner piece
# python .\main.py -p .\Images\By_12_Piece_B.jpg -s 1x1

# 6x6 unordered
# python .\main.py -p .\Images\dino36.jpg -t reverse -s 6x6
# 6x6 ordered
# python .\main.py -p .\Images\dino36ordered.jpg -t reverse -s 6x6 -o