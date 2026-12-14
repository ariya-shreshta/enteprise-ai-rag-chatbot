"""
Tool definitions for LLM function calling.

get_employee_context(user_id) fetches profile, manager, and team in parallel.
Total time should be ~1s, not ~3s.
"""

import asyncio
from typing import Dict, Any


async def get_employee_context(user_id: str) -> Dict[str, Any]:
    """
    Fetch employee profile, manager, and team in parallel.

    Each mock API call takes 1 second, but we run them concurrently
    using asyncio.gather, so total time is ~1 second.

    Args:
        user_id: Employee ID from JWT

    Returns:
        Dict with profile, manager, and team info
    """
    # Run all three fetches in parallel
    profile, manager, team = await asyncio.gather(
        _fetch_profile(user_id),
        _fetch_manager(user_id),
        _fetch_team(user_id),
    )

    return {
        "profile": profile,
        "manager": manager,
        "team": team,
    }


# =============================================================================
# MOCK API CALLS — each simulates 1 second network delay
# =============================================================================
async def _fetch_profile(user_id: str) -> Dict[str, Any]:
    """Mock profile API — 1 second delay."""
    await asyncio.sleep(1)
    return {"name": "Jane Doe", "grade": "Senior"}


async def _fetch_manager(user_id: str) -> Dict[str, Any]:
    """Mock manager API — 1 second delay."""
    await asyncio.sleep(1)
    return {"manager": "John Smith"}


async def _fetch_team(user_id: str) -> Dict[str, Any]:
    """Mock team API — 1 second delay."""
    await asyncio.sleep(1)
    return {"team_size": 8, "team_name": "Platform"}


# =============================================================================
# TOOL DEFINITION FOR LLM — OpenAI function calling format
# =============================================================================
EMPLOYEE_CONTEXT_TOOL = {
    "type": "function",
    "function": {
        "name": "get_employee_context",
        "description": "Get employee profile, manager, and team information",
        "parameters": {
            "type": "object",
            "properties": {
                "user_id": {
                    "type": "string",
                    "description": "Employee ID",
                }
            },
            "required": ["user_id"],
        },
    },
}
