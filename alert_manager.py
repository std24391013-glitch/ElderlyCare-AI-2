
class AlertManager:

    def __init__(self, send_alert_function):
        self.send_alert = send_alert_function
        self.alert_sent = False

    def process_status(self, status):

        if status == "Check Required":

            if not self.alert_sent:

                self.send_alert(
                    "تنبيه من ElderlyCare AI\n"
                    "توجد وضعية تحتاج إلى التحقق.\n"
                    "يرجى الاطمئنان على كبير السن."
                )

                self.alert_sent = True

        else:
            self.alert_sent = False

        return status
