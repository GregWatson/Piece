# Jigsaw Puzzle Solver

## Project setup

- Uses Python with cv2 and numpy libraries.
- Target platform is Microsoft Windows 11

## Program Objective

- The program must take an input image of a completed jigsaw puzzle and an
  input image of a jigsaw puzzle that needs to be solved and solve it by:
- Detecting the individual pieces, identifying their edges.
- Determining the correct order in which the pieces should be placed so
  as to compose the original image.
- A piece has four sides.
- Each side can be one of three types:

1. straight edge. These straight edges only go at the outermost edges of the finished puzzle.
2. a convex curve (called a tab)
3. a concave curve (called a blank)
   For every tab side there must be a corresponding blank side on another piece.

- The program should output an image of the solved puzzle by showing the pieces
  in their correct order with all edges aligned.

## Input/Output

- input one is a JPEG or PNG file of the completed puzzle.
- input two is a JPEG or PNG file of all of the individual pieces in random rotations and locations.

## Project Structure

Directories:

1. This directory contains the main program and test data
2. `../FL_Lib`: Contains core functions for image processing, edge detection, etc.
