"""Build the GPSR speech, planning and execution tree."""

import json
from operator import eq
from pathlib import Path
from time import monotonic

import py_trees
from robotino_bts.behaviors.set_grammar_mode import SetGrammarMode
from robotino_bts.behaviors.talk_behaviors import SayTextBehaviour
from robotino_bts.behaviors.wait_for_text import WaitForText


class SayGpsrPrompt(SayTextBehaviour):
    """Allow time for the task manager to discover Robotino's TTS service."""

    def initialise(self):
        self._discovery_deadline = monotonic() + 10.0
        self._speaking = False

    def update(self):
        if not self._speaking:
            if self._client is None or not self._client.service_is_ready():
                if monotonic() < self._discovery_deadline:
                    return py_trees.common.Status.RUNNING
                self.node.get_logger().error(
                    f"Timed out discovering {self.service_name} after 10 seconds",
                )
                return py_trees.common.Status.FAILURE
            super().initialise()
            self._speaking = True
        return super().update()


class InstructionTimeout(py_trees.decorators.Timeout):
    """Log when the listener times out without hearing a command."""

    def __init__(self, node):
        super().__init__(
            name="ListenWithTimeout",
            child=WaitForText(name="GetInstruction", node=node),
            duration=15.0,
        )
        self.node = node

    def update(self):
        status = super().update()
        if status == py_trees.common.Status.FAILURE:
            self.node.get_logger().warning("No instruction heard within 15 seconds")
        return status


def _speech_listener(node, grammar_path):
    listen = InstructionTimeout(node)
    if not grammar_path:
        return listen

    try:
        phrases = json.loads(Path(grammar_path).expanduser().read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read GPSR grammar {grammar_path!r}: {error}") from error
    if not isinstance(phrases, list) or not all(
        isinstance(phrase, str) and phrase.strip() for phrase in phrases
    ) or not any(phrase.strip() != "[unk]" for phrase in phrases):
        raise ValueError("GPSR grammar requires a JSON array of non-empty spoken phrases")

    # Restore FREE even if listening times out, then forward the listen result.
    listen_status = "gpsr_listen_status"
    return py_trees.composites.Sequence(
        name="ListenWithGpsrGrammar",
        memory=True,
        children=[
            SetGrammarMode(name="SetGpsrGrammar", node=node, mode="CUSTOM", phrases=phrases),
            py_trees.decorators.FailureIsSuccess(
                name="AlwaysRestoreGrammar",
                child=py_trees.decorators.StatusToBlackboard(
                    name="SaveListenStatus", child=listen, variable_name=listen_status,
                ),
            ),
            SetGrammarMode(name="RestoreFreeGrammar", node=node, mode="FREE", phrases=[]),
            py_trees.behaviours.CheckBlackboardVariableValue(
                name="InstructionReceived",
                check=py_trees.common.ComparisonExpression(
                    listen_status, py_trees.common.Status.SUCCESS, eq,
                ),
            ),
        ],
    )


def create_behavior_tree(node, grammar_path=""):
    """Capture and execute one spoken command."""
    from takeshi_tree.behaviors.execute_gpsr_plan import ExecuteGpsrPlan
    from takeshi_tree.behaviors.request_gpsr_plan import RequestGpsrPlan

    sequence = py_trees.composites.Sequence(
        name="GPSR",
        memory=True,
        children=[
            SayGpsrPrompt(
                name="Say",
                node=node,
                text="Give me instructions.",
                wait=True,
            ),
            py_trees.timers.Timer(name="AfterPromptCooldown", duration=1.8),
            _speech_listener(node, grammar_path),
            RequestGpsrPlan(node),
            ExecuteGpsrPlan(node),
        ],
    )
    root = py_trees.decorators.OneShot(
        name="ROOT",
        child=sequence,
        policy=py_trees.common.OneShotPolicy.ON_COMPLETION,
    )
    return py_trees.trees.BehaviourTree(root)
