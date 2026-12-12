import argparse
import math

import cv2

from src.camera import Camera
from src.calibration import Calibration


WINDOW_NAME = "Camera Calibration"


def main():

    parser = argparse.ArgumentParser(
        description="Interactive Camera Calibration"
    )

    parser.add_argument(
        "--source",
        type=int,
        default=0,
        help="Camera index"
    )

    parser.add_argument(
        "--distance",
        type=float,
        default=30.0,
        help="Reference distance in centimeters"
    )

    args = parser.parse_args()

    if not math.isfinite(args.distance) or args.distance <= 0:
        print("Reference distance must be positive.")
        return

    try:
        camera = Camera(args.source)

    except RuntimeError as error:
        print(f"Error: {error}")
        return

    calibration = Calibration()

    points = []

    frozen_frame = None

    message = "Press SPACE to freeze the camera"

    def mouse_callback(event, x, y, flags, param):

        nonlocal message

        if event == cv2.EVENT_LBUTTONDOWN:

            if frozen_frame is None:
                message = "Freeze the image first"
                return

            if len(points) < 2:

                points.append((x, y))

                print(
                    f"Point {len(points)} selected: "
                    f"({x}, {y})"
                )

                if len(points) == 1:
                    message = "Select second point"

                elif len(points) == 2:
                    message = "Press S to save"

    print("=" * 55)
    print("CAMERA CALIBRATION")
    print("=" * 55)

    print(f"Reference distance: {args.distance} cm")

    print("SPACE : Freeze camera frame")
    print("LEFT CLICK : Select reference points")
    print("R : Reset calibration")
    print("S : Save calibration")
    print("Q : Quit")

    try:

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_AUTOSIZE
        )

        cv2.setMouseCallback(
            WINDOW_NAME,
            mouse_callback
        )

        while True:

            if frozen_frame is None:

                frame = camera.read_frame()

                if frame is None:
                    print("Unable to read camera frame.")
                    break

                raw_frame = frame.copy()

            else:

                raw_frame = frozen_frame.copy()

            display = raw_frame.copy()

            height, width = display.shape[:2]

            # Draw selected reference points
            for index, point in enumerate(points):

                cv2.circle(
                    display,
                    point,
                    5,
                    (0, 0, 255),
                    -1
                )

                cv2.putText(
                    display,
                    f"P{index + 1}",
                    (point[0] + 8, point[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2
                )

            # Draw measurement line
            if len(points) == 2:

                cv2.line(
                    display,
                    points[0],
                    points[1],
                    (0, 255, 0),
                    2
                )

                pixel_distance = math.dist(
                    points[0],
                    points[1]
                )

                scale = pixel_distance / args.distance

                cv2.putText(
                    display,
                    f"Distance: {pixel_distance:.2f} px",
                    (15, height - 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    display,
                    f"Scale: {scale:.3f} px/cm",
                    (15, height - 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2
                )

            # Draw instruction panel
            cv2.rectangle(
                display,
                (0, 0),
                (width, 65),
                (25, 25, 25),
                -1
            )

            cv2.putText(
                display,
                f"CALIBRATION | {args.distance:g} cm",
                (12, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

            cv2.putText(
                display,
                message,
                (12, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            cv2.putText(
                display,
                "SPACE: Freeze | R: Reset | S: Save | Q: Quit",
                (10, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1
            )

            cv2.imshow(
                WINDOW_NAME,
                display
            )

            key = cv2.waitKey(1) & 0xFF

            # Freeze current frame
            if key == 32:

                if frozen_frame is None:

                    frozen_frame = raw_frame.copy()

                    points.clear()

                    message = "Select first point"

                    print("Camera frame frozen.")

            # Reset reference points
            elif key in (ord("r"), ord("R")):

                points.clear()

                frozen_frame = None

                message = "Press SPACE to freeze the camera"

                print("Calibration reset.")

            # Save calibration
            elif key in (ord("s"), ord("S")):

                if len(points) != 2:

                    message = "Select exactly two points"
                    continue

                try:

                    scale = calibration.calculate(
                        point1=points[0],
                        point2=points[1],
                        reference_cm=args.distance,
                        resolution=(width, height)
                    )

                    calibration.save()

                    print("=" * 55)
                    print("CALIBRATION SUCCESSFUL")
                    print("=" * 55)

                    print(
                        f"Pixels per centimeter: "
                        f"{scale:.4f}"
                    )

                    print(
                        f"Resolution: "
                        f"{width} x {height}"
                    )

                    print(
                        f"Reference distance: "
                        f"{args.distance} cm"
                    )

                    break

                except ValueError as error:

                    message = str(error)
                    print(error)

            # Exit application
            elif key in (ord("q"), ord("Q"), 27):

                print("Calibration cancelled.")
                break

    finally:

        camera.release()

        cv2.destroyAllWindows()

        print("Camera released successfully.")


if __name__ == "__main__":
    main()