import unittest
from unittest.mock import patch

from rater import grade, rubric, partner, clean, grammar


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
            focus = {"plan": "agreement", "talk": "home", "discuss": "source"}[task]
            with patch(
                "rater.generate",
                side_effect=[
                    reply,
                    dict(
                        band="C",
                        quote="Ich möchte",
                        reason="A test for structured grammar feedback.",
                    ),
                    *(
                        [
                            dict(
                                band="C",
                                quote="Ich möchte",
                                reason="The intended meaning is unclear.",
                            )
                        ]
                        if provider == "telc"
                        else []
                    ),
                    dict(skill=focus),
                ],
            ):
                result = grade(self.sample(provider, task))
                self.assertEqual(result["score"], expected)
                self.assertTrue(all(not r["quote"] for r in result["rows"][:-1]))

    def test_delivery_is_separate(self):
        clean_reply = "Ich möchte am Samstag ins Kino gehen."
        noisy = "Ähm, ich ich möchte ... am [Pause 3s] Samstag äh ins Kino gehen."
        self.assertEqual(clean(noisy), clean_reply)
        self.assertEqual(clean("Um 16 Uhr, nein, um 19 Uhr."), "Um 19 Uhr.")
        self.assertEqual(
            clean("Ich gehen sehr sehr gerne."), "Ich gehen sehr sehr gerne."
        )
        self.assertEqual(
            clean("Wir möchte möchten um sieben gehen."), "Wir möchten um sieben gehen."
        )
        with patch(
            "rater.generate",
            return_value=dict(
                band="A", quote="Ich möchte", reason="The verb agrees with the subject."
            ),
        ) as g:
            for t in (clean_reply, noisy):
                grammar([dict(candidate=clean(t), partner="SECRET", seconds=13)], True)
            self.assertEqual(g.call_args_list[0], g.call_args_list[1])
            self.assertNotIn("SECRET", g.call_args.args[0])

    def test_reject_delivery_reason(self):
        with patch(
            "rater.generate",
            return_value=dict(
                band="D", quote="Ich möchte", reason="Long pauses and filler words."
            ),
        ):
            with self.assertRaises(ValueError):
                grammar([dict(candidate="Ich möchte")], True)

    def test_partner_uses_history_and_rejects_repeated_questions(self):
        d = self.sample("telc", "plan")
        with patch(
            "rater.generate",
            side_effect=[
                {"dein_beitrag": "Wann?"},
                {"dein_beitrag": "Samstag passt mir. Wer kommt noch mit?"},
            ],
        ) as g:
            self.assertIn("Wer kommt", partner(d)["text"])
            for turn in d["turns"]:
                self.assertIn(turn["text"], g.call_args.args[0])
            self.assertTrue(g.call_args.kwargs["dialogue"])
        with patch(
            "rater.generate",
            return_value={"dein_beitrag": "Keine Frage.", "frage": "Kein Fragesatz."},
        ):
            with self.assertRaises(ValueError):
                partner(d)


if __name__ == "__main__":
    unittest.main()
