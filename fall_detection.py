
import time


class FallDetector:

    def __init__(self):
        self.previous_posture = None
        self.change_time = None

    def detect(self, posture):

        current_time = time.time()

        if posture in ["Unknown", "Uncertain"]:
            self.change_time = None
            self.previous_posture = posture
            return "Insufficient Data"

        if posture == "Possibly Horizontal":

            if self.previous_posture != "Possibly Horizontal":
                self.change_time = current_time

            elif self.change_time is not None:
                elapsed = current_time - self.change_time

                if elapsed >= 5:
                    self.previous_posture = posture
                    return "Check Required"

        else:
            self.change_time = None

        self.previous_posture = posture

        return "Normal Monitoring"
