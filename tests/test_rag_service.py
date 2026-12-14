import unittest
from unittest.mock import Mock

from app.rag_service import (
    MAX_COSINE_DISTANCE,
    SUPPORTING_COSINE_DISTANCE,
    RAGService,
)
from app.rbac import build_rbac_filter


class RAGServiceTests(unittest.TestCase):
    def setUp(self):
        self.service = object.__new__(RAGService)
        self.service.model = Mock()
        self.service.model.encode.return_value.tolist.return_value = [0.1, 0.2]
        self.service.collection = Mock()
        self.user = {"department": "hr", "level": 1}

    def mock_results(self, distances, source_files=None):
        source_files = source_files or [
            f"policy-{i}.pdf" for i in range(len(distances))
        ]
        self.service.collection.query.return_value = {
            "documents": [[f"chunk {i}" for i in range(len(distances))]],
            "metadatas": [[
                {
                    "department": "hr",
                    "access_level": 1,
                    "source_file": source_files[i],
                    "page": 1,
                }
                for i in range(len(distances))
            ]],
            "distances": [distances],
        }

    def test_keeps_only_chunks_within_distance_cutoff_and_applies_rbac(self):
        self.mock_results([0.25, MAX_COSINE_DISTANCE, MAX_COSINE_DISTANCE + 0.01])

        chunks = self.service.retrieve("leave policy", self.user)

        self.assertEqual([chunk["text"] for chunk in chunks], ["chunk 0", "chunk 1"])
        self.service.collection.query.assert_called_once()
        self.assertEqual(
            self.service.collection.query.call_args.kwargs["where"],
            build_rbac_filter(self.user),
        )

    def test_includes_supporting_chunks_from_a_strongly_matched_document(self):
        distances = [
            0.275478,
            0.400421,
            0.421810,
            SUPPORTING_COSINE_DISTANCE,
            SUPPORTING_COSINE_DISTANCE + 0.01,
        ]
        self.mock_results(
            distances,
            [
                "strategic_plan.pdf",
                "strategic_plan.pdf",
                "strategic_plan.pdf",
                "strategic_plan.pdf",
                "compensation_committee.pdf",
            ],
        )

        chunks = self.service.retrieve("strategic plan priorities", self.user)

        self.assertEqual([chunk["text"] for chunk in chunks], [
            "chunk 0",
            "chunk 1",
            "chunk 2",
            "chunk 3",
        ])

    def test_returns_no_chunks_when_all_matches_are_weak(self):
        self.mock_results([MAX_COSINE_DISTANCE + 0.01, 0.8])

        self.assertEqual(self.service.retrieve("unrelated question", self.user), [])

    def test_rbac_filter_keeps_department_and_access_level_rules(self):
        users_and_expected_departments = [
            ({"department": "hr", "level": 1}, "hr"),
            ({"department": "finance", "level": 1}, "finance"),
            ({"department": "exec", "level": 3}, "exec"),
        ]

        for user, department in users_and_expected_departments:
            with self.subTest(user=user):
                self.assertEqual(
                    build_rbac_filter(user),
                    {
                        "$and": [
                            {"access_level": {"$lte": user["level"]}},
                            {
                                "$or": [
                                    {"department": department},
                                    {"department": "hr"},
                                ]
                            },
                        ]
                    },
                )


if __name__ == "__main__":
    unittest.main()
