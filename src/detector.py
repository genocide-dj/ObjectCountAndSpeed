import cv2
import numpy as np


class ObjectDetector:
    """Detect bright circular objects on a dark conveyor."""

    def __init__(self):

        # Detection region for the virtual conveyor
        self.roi_top = 160
        self.roi_bottom = 440

        # Object size constraints
        self.min_radius = 17
        self.max_radius = 45

        # Morphological kernel
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (5, 5)
        )

        # Kernel for finding local distance peaks
        self.peak_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (25, 25)
        )

    def preprocess(self, frame):
        """Extract and clean the conveyor object region."""

        height, width = frame.shape[:2]

        if height < self.roi_bottom:
            raise ValueError(
                "Frame is too small for configured ROI."
            )

        # Extract region of interest
        roi = frame[
            self.roi_top:self.roi_bottom,
            0:width
        ]

        # Reduce image noise
        blurred = cv2.GaussianBlur(
            roi,
            (5, 5),
            0
        )

        # Convert BGR image into HSV
        hsv = cv2.cvtColor(
            blurred,
            cv2.COLOR_BGR2HSV
        )

        # Extract brightness channel
        brightness = hsv[:, :, 2]

        # Estimate background brightness
        background = float(
            np.median(brightness)
        )

        # Adjust threshold according to illumination
        threshold_value = int(
            np.clip(
                background * 1.8,
                45,
                220
            )
        )

        # Separate objects from background
        _, mask = cv2.threshold(
            brightness,
            threshold_value,
            255,
            cv2.THRESH_BINARY
        )

        # Remove small noise regions
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            self.kernel
        )

        # Fill small gaps
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            self.kernel
        )

        return mask

    def detect(self, frame):
        """Detect independent object centers."""

        mask = self.preprocess(frame)

        # Calculate distance from background pixels
        distance = cv2.distanceTransform(
            mask,
            cv2.DIST_L2,
            5
        )

        # Find local maximum distance values
        dilated = cv2.dilate(
            distance,
            self.peak_kernel
        )

        peaks = (
            (distance >= dilated - 0.1)
            & (distance >= self.min_radius)
        )

        peaks = peaks.astype(np.uint8) * 255

        # Group neighboring peak pixels
        number, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                peaks,
                connectivity=8
            )
        )

        detections = []

        frame_height, frame_width = frame.shape[:2]

        for index in range(1, number):

            local_x = int(
                round(centroids[index][0])
            )

            local_y = int(
                round(centroids[index][1])
            )

            radius = int(
                round(distance[local_y, local_x])
            )

            if not (
                self.min_radius <= radius <= self.max_radius
            ):
                continue

            # Convert ROI coordinates to frame coordinates
            center_x = local_x
            center_y = local_y + self.roi_top

            # Ignore partial objects at image boundaries
            if (
                center_x - radius < 2
                or center_x + radius >= frame_width - 2
            ):
                continue

            # Suppress duplicate nearby detections
            duplicate = False

            for existing in detections:

                previous_x, previous_y = existing["center"]

                separation = np.hypot(
                    center_x - previous_x,
                    center_y - previous_y
                )

                if separation < 20:
                    duplicate = True
                    break

            if duplicate:
                continue

            # Construct bounding box
            x1 = max(0, center_x - radius)
            y1 = max(0, center_y - radius)

            x2 = min(
                frame_width - 1,
                center_x + radius
            )

            y2 = min(
                frame_height - 1,
                center_y + radius
            )

            detection = {
                "center": (center_x, center_y),
                "bbox": (x1, y1, x2, y2),
                "radius": radius
            }

            detections.append(detection)

        return detections, mask

    def draw_detections(self, frame, detections):
        """Draw detection boxes and object centers."""

        display = frame.copy()

        # Draw ROI boundaries
        cv2.line(
            display,
            (0, self.roi_top),
            (frame.shape[1] - 1, self.roi_top),
            (255, 180, 0),
            1
        )

        cv2.line(
            display,
            (0, self.roi_bottom),
            (frame.shape[1] - 1, self.roi_bottom),
            (255, 180, 0),
            1
        )

        for detection in detections:

            x1, y1, x2, y2 = detection["bbox"]

            center = detection["center"]

            # Green bounding box
            cv2.rectangle(
                display,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Red centroid
            cv2.circle(
                display,
                center,
                4,
                (0, 0, 255),
                -1
            )

            # Object label
            cv2.putText(
                display,
                "Object",
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
                cv2.LINE_AA
            )

        return display