
class MovementAnalyzer:

    def analyze(self, landmarks):

        if landmarks is None:
            return "Unknown"

        points = landmarks.landmark

        left_shoulder = points[11]
        right_shoulder = points[12]

        left_hip = points[23]
        right_hip = points[24]

        required_points = [
            left_shoulder,
            right_shoulder,
            left_hip,
            right_hip
        ]

        for point in required_points:

            if point.visibility < 0.6:
                return "Unknown"

        shoulder_x = (
            left_shoulder.x + right_shoulder.x
        ) / 2

        shoulder_y = (
            left_shoulder.y + right_shoulder.y
        ) / 2

        hip_x = (
            left_hip.x + right_hip.x
        ) / 2

        hip_y = (
            left_hip.y + right_hip.y
        ) / 2

        horizontal = abs(shoulder_x - hip_x)
        vertical = abs(shoulder_y - hip_y)

        if horizontal > vertical * 1.5:
            return "Possibly Horizontal"

        elif vertical > horizontal * 1.5:
            return "Possibly Upright"

        return "Uncertain"
