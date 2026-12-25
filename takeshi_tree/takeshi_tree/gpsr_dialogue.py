"""Runtime dialogue support for the GPSR planner process."""

import json


DIALOGUE_PROMPT = """
Lead, escort and guide mean the same thing. Use guide_person with destination
set to a known navigation ID. If a pickup location is specified, navigate_to
that location first. For example, escort someone from the kitchen to the living
room: navigate_to(location="kitchen"), guide_person(destination="living_room").
guide_person already searches here, approaches one person, says "Please follow me."
and navigates. Do not add separate detection, approach or speech steps for this.
For a colored shirt pass only top_color to guide_person. Garment type is not checked.
For "lead a person wearing a white shirt from the kitchen to the living room" use
navigate_to with location kitchen, then guide_person with destination living_room,
top_color white. Do not add find_person_by_attributes. The guide checks the shirt
color of one visible person before approaching and stops on a mismatch.
It cannot verify the person follows, track them or select by name or gesture.
To find one person by attributes, navigate_to the room then use
find_person_by_attributes with location and all requested filters: face_id,
posture (standing, sitting, lying), gesture (raising_right_arm, raising_left_arm,
pointing_left, pointing_right), top_color and top_type (shirt, t-shirt, blouse,
sweater, hoodie, jacket, coat, dress, top). This searches three head views.
For find-and-report tasks set require_match to false, return to gpsr_instruction_point
and say "{search_report}" to report either outcome. For interaction use
require_match true so a miss stops execution. Never follow this search with
approach_person or guide_person. Attribute search cannot localize a match.
For a person description use scan_person with empty args when one person is in
view, then say with text "{person_report}". For a remote person navigate to the
room, detect_person, scan_person and return to gpsr_instruction_point before
saying the report. Scan before moving close so legs remain visible. Available
speech fields are {face_id}, {posture}, {gestures}, {top_color}, {top_type}.
These may be unknown. scan_person alone does not search.
For shirt color questions use get_shirt_color with empty args, then say with
text "{shirt_report}". For the operator, do this in place. For someone in a
room, navigate there, detect_person, approach_person, get_shirt_color, return
to gpsr_instruction_point and say "{shirt_report}" instead of report_results.
This inspects one visible person only. It cannot select or count people by clothing.
For requests to answer someone's question, the question is heard at execution
time. Never reject such a task because the question isn't in the command.
Use ask with prompt "What is your question?" then answer with empty args.
ask speaks its prompt and waits for a fresh reply. answer uses the last ask
or listen reply and speaks a generated answer. For collecting information
like a name, use ask then say with {speech_last_text} instead.
For a person raising their right arm in the kitchen, navigate_to kitchen,
then find_person_by_attributes with location kitchen and gesture raising_right_arm, then ask, then answer.
require_pose checks for a match in the current view before dialogue. It does
not localize a target for approach_person. Do not approach an arbitrary person.
For pose counts use classify_pose instead, which also permits zero matches.
Pose labels: standing, sitting, lying, raising_left_arm, raising_right_arm,
pointing_left, pointing_right, waving.
"""


def answer_request(model, request, response, logger):
    """Use the existing PlanGpsr transport for a text-only /gpsr/answer reply."""
    question = request.command.strip()
    if not question:
        response.error = 'A question is required'
        return response
    try:
        reply = model.invoke([
            ('system', 'You are Takeshi, a service robot. Answer the spoken question '
             'in one or two short sentences suitable for speech. Use plain text. '
             'Do not execute commands or claim observations. Say when you do not know.'),
            ('human', question),
        ]).text.strip()
        if not reply:
            response.error = 'Empty answer'
            return response
        response.plan_json = json.dumps({'answer': reply})
        response.success = True
    except Exception as exc:
        response.error = f'Answer generation failed ({type(exc).__name__})'
        logger.error(response.error)
    return response
