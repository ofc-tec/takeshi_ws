"""First follow-human milestone: acquire a person and approach once."""

import py_trees
from robotino_bts.behaviors.talk_behaviors import SayTextBehaviour

from takeshi_tree.behaviors.approach_person import ApproachPerson
from takeshi_tree.behaviors.move_to_named_pose import MoveToNamedPose
from takeshi_tree.trees.find_person import create_find_person


class _Announcement(SayTextBehaviour):
    """Wait for DDS discovery inside the existing optional speech timeout."""

    def initialise(self):
        if self._client is None:
            self.setup()
        self.sent = False

    def update(self):
        if not self.sent:
            if not self._client.service_is_ready():
                return py_trees.common.Status.RUNNING
            super().initialise()
            self.sent = True
        return super().update()


def _announce(node, name, text):
    """Let each short phrase finish, with a bounded wait for TTS."""
    speech = _Announcement(name=name, node=node, text=text, wait=True)
    return py_trees.decorators.FailureIsSuccess(
        name=f'Optional{name}',
        child=py_trees.decorators.Timeout(name=f'{name}Timeout', child=speech, duration=3.0),
    )


def _search_result():
    # FindPerson also completes successfully after a valid empty scan.
    if py_trees.blackboard.Blackboard.exists('human_tf'):
        return 'Human found.'
    return "I couldn't find anyone."


def create_behavior_tree(node):
    """Scan from the current position without navigation waypoints or GPSR."""
    sequence = py_trees.composites.Sequence(
        name='FollowHuman',
        memory=True,
        children=[
            MoveToNamedPose(name='ArmGo', node=node, group='arm', target='go'),
            _announce(node, 'SaySearching', 'Looking for a person.'),
            create_find_person(node, 'current location'),
            _announce(node, 'SaySearchResult', _search_result),
            ApproachPerson(node, distance=1.5),
            _announce(node, 'SayWaitingForMovement', "Waiting for you to move."),
        ],
    )
    root = py_trees.decorators.OneShot(
        name='ROOT', child=sequence, policy=py_trees.common.OneShotPolicy.ON_COMPLETION,
    )
    return py_trees.trees.BehaviourTree(root)
