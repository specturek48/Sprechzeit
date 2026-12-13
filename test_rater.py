import unittest
from unittest.mock import patch

from rater import grade, rubric


class GradingTests(unittest.TestCase):
    def sample(self, provider, task):
        return dict(
            provider=provider,
            task=task,
            topic="Kino",
            turns=[
                {
                    "partner": "Wann?",
                    "text": "Ich möchte gerne am Freitag mit meinen Freunden ins Kino gehen. Wann hast du Zeit?",
                },
                {
                    "partner": "Am Samstag.",
                    "text": "Dann treffen wir uns am Samstag um sieben direkt vor dem Kino. Ich kaufe die Karten.",
                },
            ],
        )

    def test_scales(self):
        for provider in ("goethe", "osd"):
            for task, maximum in (("plan", 28), ("talk", 40)):
                self.assertEqual(
                    sum(p[0] for p in rubric(provider, task).values()), maximum
                )
        self.assertEqual(rubric("telc", "plan")["Aufgabenbewältigung"], [8, 6, 2, 0])
        with self.assertRaises(ValueError):
            rubric("telc", "talk")

    def test_no_grade_for_insufficient_sample(self):
        d = self.sample("goethe", "plan")
        d["turns"] = d["turns"][:1]
        with self.assertRaises(ValueError):
            grade(d)

    def test_scores_and_quote_filter(self):
        for provider, task, expected in [
            ("telc", "discuss", 6),
            ("telc", "plan", 6),
            ("osd", "plan", 14),
            ("goethe", "talk", 23),
        ]:
            reply = {
                k: dict(band="C", quote="Never actually said", why="test")
                for k in rubric(provider, task)
            }
            reply.update(
                next="Try again",
                example="Am Freitag.",
                coverage=dict(
                    outline="yes",
                    experience="yes",
                    home="yes",
                    balance="brief",
                    closing="missing",
                ),
            )
            with patch("rater.generate", return_value=reply):
                result = grade(self.sample(provider, task))
                self.assertEqual(result["score"], expected)
                self.assertTrue(all(not r["quote"] for r in result["rows"]))


if __name__ == "__main__":
    unittest.main()
