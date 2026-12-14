"""Offline test of the Signals (scripts/setup_monitors.py): each scores a completed turn of the agent, so its judge's
prompt may use only the variables Weave fills in for a turn. The Dec 12 turn monitor used a call's ({question},
{output}) and Weave never ran it. No API key or network needed.
Run: python tests/test_monitors.py
"""
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import setup_monitors as M  # noqa: E402

# the variables of an agent-turn judge's prompt (W&B's Weave SDK reference: wandb/skills, WEAVE_SDK.md)
TURN_VARIABLES = {"agent_name", "agent_description", "conversation_name", "system_instructions", "input_messages",
                  "output_messages", "status_code", "status_message"}


def test_signal_prompts_use_turn_variables():
    assert sorted(M.SIGNALS) == ["escalated", "likely-wrong", "response-quality"]
    for tag, prompt in M.SIGNALS.items():
        used = {field for _, field, _, _ in string.Formatter().parse(prompt) if field}
        assert {"input_messages", "output_messages"} <= used <= TURN_VARIABLES, (tag, used - TURN_VARIABLES)
        # it renders (every other brace is doubled), and asks for Weave's answer shape: {"scores": [...]}
        assert '{"scores": [' in prompt.format(**{v: "x" for v in used}), tag


def test_signals_watch_the_agents_turns():
    # a signal is a monitor on completed turns, filtered to this agent (the judges' own calls are turns too)
    assert M.SIGNAL_OP == "weave.genai.turn_ended" and M.AGENT == "ja-sql-analyst"
    assert M.AGENT_TURNS.model_dump(by_alias=True, mode="json")["$expr"] == {
        "$eq": [{"$getField": "agent_name"}, {"$literal": "ja-sql-analyst"}]}


if __name__ == "__main__":
    test_signal_prompts_use_turn_variables()
    test_signals_watch_the_agents_turns()
    print("monitor tests passed")
