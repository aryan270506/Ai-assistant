"""Spoken summary of a verified local controller status result."""


def describe_status(status):
    battery = status["battery"]
    if battery is None:
        return "The controller is online. Battery information is unavailable."
    charging = " and charging" if status.get("charging") else ""
    return f"The controller is online. Battery is at {battery}%{charging}."
