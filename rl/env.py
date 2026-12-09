"""The puzzle as a cookbook tool-use Env: the same object for evals and (later) RL.

One episode = one PuzzleTask. The first user message shows every piece as an image with its ID, the grid size and
the rules. Each assistant turn may make any number of tool calls (place / remove / finish); they run in order.
After each turn the last tool result also shows the board (piece-ID grid and tray) as text.

The episode ends when the model calls finish(), replies without a tool call, hits max_turns, makes too many
malformed calls in a row, or runs out of context. The final board is scored however the episode ends; the reward
is a weighted mix of direct and neighbor accuracy (see rl/board.py), with no reward for individual moves.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from tinker_cookbook.renderers import ImagePart, Message, Renderer, TextPart
from tinker_cookbook.rl.message_env import EnvFromMessageEnv
from tinker_cookbook.rl.rollout_limits import ParseErrorPolicy
from tinker_cookbook.tool_use import simple_tool_result, tool
from tinker_cookbook.tool_use.agent_tool_message_env import AgentToolMessageEnv
from tinker_cookbook.tool_use.types import ToolResult

from rl.board import Board
from rl.puzzle import PuzzleTask, piece_image


@dataclass
class EnvSettings:
    max_turns: int = 30
    context_window: int = 65536
    max_generation_tokens: int | None = 8192   # per turn
    max_consecutive_parse_errors: int = 2
    parse_error_penalty: float = 0.05
    w_direct: float = 0.5                      # reward = w_direct * direct + (1 - w_direct) * neighbors
    show_board_every_turn: bool = True


SYSTEM_PROMPT = """You are solving a jigsaw puzzle. You are shown every piece as an image, labeled with its ID. \
Assemble the picture by placing each piece in its cell on a {rows} x {cols} grid.

Coordinates are (row, col), zero-indexed: (0, 0) is the top-left cell, row increases downward, col increases to \
the right. Pieces are shown upright: they never need rotating. Each piece image shows one piece on a magenta background: \
the magenta is never part of the picture. A tab is a knob that sticks out \
past the piece's square; a blank is a notch cut into it. Pieces on the border of the puzzle have straight \
outer edges; inner edges have tabs and blanks that interlock with the neighboring piece, and the picture continues \
across each edge.

Tools:
- place(piece, row, col): put a piece in an empty cell. If the piece is already on the board, it moves there.
- remove(piece): take a piece off the board, back to the tray.
- finish(): end the puzzle. Your score is the final board: how many pieces are in their correct cells.

You can make several tool calls in one turn; they run in order. After each turn you see the board. A cell can \
hold only one piece: to put a piece where another one is, remove that one first. Invalid moves (an occupied cell, \
coordinates off the board, an unknown piece) do nothing, and the result says why. Call finish() when you are done."""


class PuzzleTools:
    """The tools for one episode, sharing one Board."""

    def __init__(self, task: PuzzleTask):
        self.task = task
        self.board = Board(task.rows, task.cols, task.true_rc)
        self.finished = False

    @tool
    async def place(
        self,
        piece: Annotated[int, "ID of the piece to place"],
        row: Annotated[int, "target row, 0 at the top"],
        col: Annotated[int, "target column, 0 at the left"],
    ) -> ToolResult:
        """Put a piece in an empty cell. A piece already on the board moves there."""
        _, msg = self.board.place(piece, row, col)
        return simple_tool_result(msg)

    @tool
    async def remove(self, piece: Annotated[int, "ID of the piece to take off the board"]) -> ToolResult:
        """Take a piece off the board, back to the tray."""
        _, msg = self.board.remove(piece)
        return simple_tool_result(msg)

    @tool
    async def finish(self) -> ToolResult:
        """End the puzzle. The final board is scored."""
        self.finished = True
        return simple_tool_result("finished", should_stop=True)

    def all(self) -> list:
        return [self.place, self.remove, self.finish]


class PuzzleMessageEnv(AgentToolMessageEnv):
    """AgentToolMessageEnv that appends the board to the last tool result of each turn."""

    puzzle_tools: PuzzleTools | None = None
    show_board: bool = True

    async def _handle_tool_calls(self, tool_calls):
        msgs = await super()._handle_tool_calls(tool_calls)
        if self.show_board and msgs and self.puzzle_tools is not None and not self.puzzle_tools.finished:
            last = msgs[-1]
            last["content"] = f"{last['content']}\n\nBoard after this turn:\n{self.puzzle_tools.board.render()}"
        return msgs


def initial_messages(task: PuzzleTask, renderer: Renderer, tool_specs: list) -> list[Message]:
    parts: list = [TextPart(type="text", text=(
        f"Here are the {task.n_pieces} pieces of a {task.rows} x {task.cols} puzzle, in random order.\n"))]
    for i in range(task.n_pieces):
        parts.append(TextPart(type="text", text=f"\nPiece {i}:"))
        parts.append(ImagePart(type="image", image=piece_image(task, i)))
    parts.append(TextPart(type="text", text=(
        f"\n\nThe board is empty. Place all {task.n_pieces} pieces, then call finish().")))
    system = SYSTEM_PROMPT.format(rows=task.rows, cols=task.cols)
    return renderer.create_conversation_prefix_with_tools(tools=tool_specs, system_prompt=system) + [
        {"role": "user", "content": parts}
    ]


def build_puzzle_env(task: PuzzleTask, renderer: Renderer, settings: EnvSettings | None = None
                     ) -> tuple[EnvFromMessageEnv, PuzzleTools]:
    """Returns (env, tools). Keep `tools` to read the final board after the rollout."""
    s = settings or EnvSettings()
    tools = PuzzleTools(task)
    tool_list = tools.all()

    async def reward_fn(history: list[Message]) -> tuple[float, dict[str, float]]:
        sc = tools.board.scores()
        reward = s.w_direct * sc["direct"] + (1 - s.w_direct) * sc["neighbors"]
        return reward, {**sc, "finished": float(tools.finished)}

    policy = ParseErrorPolicy(max_consecutive=s.max_consecutive_parse_errors, penalty_per_error=s.parse_error_penalty)
    msg_env = PuzzleMessageEnv(
        tools=tool_list,
        initial_messages=initial_messages(task, renderer, [t.to_spec() for t in tool_list]),
        max_turns=s.max_turns,
        reward_fn=reward_fn,
        parse_error_policy=policy,
        tool_execution="sequential",  # moves share the board: order matters
    )
    msg_env.puzzle_tools = tools
    msg_env.show_board = s.show_board_every_turn
    env = EnvFromMessageEnv(
        renderer=renderer,
        message_env=msg_env,
        max_trajectory_tokens=s.context_window,
        max_generation_tokens=s.max_generation_tokens,
        context_overflow_reward=0.0,
        parse_error_policy=policy,
    )
    return env, tools
