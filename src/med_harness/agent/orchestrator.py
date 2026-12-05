from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

from med_harness.agent.memory_budget import VisualMemoryBudget
from med_harness.agent.trajectory_logger import JSONLTrajectoryLogger
from med_harness.core.harness import HarnessRunResult, MedHarness
from med_harness.tools.sandbox import CaseSandbox

AgentRunMetrics = HarnessRunResult


def run_diagnostic_agent(
    sandbox: CaseSandbox,
    llm_client: Any,
    max_steps: int = 6,
    max_images_in_context: int = 3,
    prune_after_commit: bool = True,
    allowed_tool_names: Optional[List[str]] = None,
    specialty_instruction: Optional[str] = None,
    trajectory_dir: Optional[Path] = None,
) -> HarnessRunResult:
    harness = MedHarness(
        model_plugin=llm_client,
        budget_plugin=VisualMemoryBudget(max_images_in_context=max_images_in_context),
        trajectory_plugin=JSONLTrajectoryLogger(trajectory_dir, sandbox.case_id) if trajectory_dir else None,
        max_steps=max_steps,
        prune_after_commit=prune_after_commit,
        minimal_tools=allowed_tool_names,
        specialty_instruction=specialty_instruction,
    )
    return harness.run(sandbox)
