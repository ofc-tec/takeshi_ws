from action_msgs.msg import GoalStatus
from moveit_msgs.msg import MoveItErrorCodes


def _constant_names(message_type, prefix=""):
    return {
        value: name[len(prefix):].lower().replace("_", " ")
        for name in dir(message_type)
        if name.isupper() and name.startswith(prefix)
        and isinstance(value := getattr(message_type, name), int)
    }


_ACTION_STATUSES = _constant_names(GoalStatus, "STATUS_")
_MOVEIT_ERRORS = _constant_names(MoveItErrorCodes)
_MOVEIT_ERRORS[MoveItErrorCodes.FAILURE] = "general failure (no specific error code)"


def describe_moveit_result(status, error_code):
    action = _ACTION_STATUSES.get(status, f"unknown status {status}")
    error = _MOVEIT_ERRORS.get(error_code.val, f"unknown error code {error_code.val}")
    details = [f"Action {action}", f"MoveIt reported {error}"]
    message = getattr(error_code, "message", "").strip()
    source = getattr(error_code, "source", "").strip()
    if message:
        details.append(message)
    if source:
        details.append(f"Source: {source}")
    return ". ".join(details)
