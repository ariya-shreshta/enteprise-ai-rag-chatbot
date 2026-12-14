"""
Central RBAC configuration and filter builder.

This is the single source of truth for:
1. Ingestion mapping: which file gets which department and access_level
2. Retrieval filter: builds DB filter from user JWT (department, level)

Used by both ingest.py (during ingestion) and rag_service.py (during queries).
"""

from typing import Dict, Any


# =============================================================================
# INGESTION MAPPING — single source of truth for file metadata
# =============================================================================
FILE_ACCESS_MAPPING: Dict[str, Dict[str, Any]] = {
    "leave_policy.pdf": {"department": "hr", "access_level": 1},
    "code_of_conduct.pdf": {"department": "hr", "access_level": 1},
    "performance_review.pdf": {"department": "hr", "access_level": 2},
    "expense_policy.pdf": {"department": "finance", "access_level": 1},
    "travel_reimbursement.pdf": {"department": "finance", "access_level": 1},
    "compensation_committee.pdf": {"department": "exec", "access_level": 3},
    "strategic_plan.pdf": {"department": "exec", "access_level": 3},
}


# def get_file_metadata(filename: str) -> Dict[str, Any]:
#     """
#     Get department and access_level for a given file.
#     Returns default if file not in mapping.
#     """
#     return FILE_ACCESS_MAPPING.get(filename, {"department": "unknown", "access_level": 0})


def get_file_metadata(filename: str) -> Dict[str, Any]:
    """
    Get department and access_level for a given file.
    Returns access_level: 99 (locked by default) if file not in mapping.
    """
    return FILE_ACCESS_MAPPING.get(filename, {"department": "unknown", "access_level": 99})


# =============================================================================
# RETRIEVAL FILTER BUILDER — converts user JWT to DB filter
# =============================================================================
def build_rbac_filter(user: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build vector DB filter from user JWT.

    Rule: user can see documents where:
        - access_level <= user.level
        - AND (department == user.department OR department == "hr")

    Args:
        user: Dict with "department" and "level" keys from JWT

    Returns:
        Filter dict compatible with Chroma query API
    """
    user_dept = user.get("department", "")
    user_level = user.get("level", 0)

    # Chroma filter format
    return {
        "$and": [
            {"access_level": {"$lte": user_level}},
            {"$or": [{"department": user_dept}, {"department": "hr"}]},
        ]
    }