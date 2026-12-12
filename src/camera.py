import cv2


class Camera:
    """Handle live camera and recorded video input."""

    def __init__(self, source=0):
        self.source = source
        self.capture = cv2.VideoCapture(source)

        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(
                f"Unable to open video source: {source}"
            )

    def read_frame(self):
        """Read a single frame from the video source."""

        success, frame = self.capture.read()

        if not success:
            return None

        return frame

    def get_resolution(self):
        """Return frame width and height."""

        width = int(
            self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        return width, height

    def get_fps(self):
        """Return the reported source frame rate."""

        return self.capture.get(cv2.CAP_PROP_FPS)

    def release(self):
        """Release camera resources."""

        self.capture.release()