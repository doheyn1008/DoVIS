import bz2
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dovis_lm.study import acquire, dataset, dialogue, evaluation, resources, tokenizer
from dovis_lm.study.common import LANGUAGES, file_sha, line_json, write_json


TEXT = {
    "ko": "고양이는 창가에 앉아 빗소리를 들었다. 가족은 저녁 식사를 마치고 서로 오늘의 이야기를 나누었다. "
          "친구가 건넨 우산은 골목 끝 작은 가게에 놓여 있었다. 동네 빵집에서 구운 식빵을 집에 가져왔다.",
    "ja": "静かな町で散歩をしたあと、駅前の店で温かいお茶を飲みました。友だちが公園で昔の話をしています。"
          "きのうは雨が降ったので、家で本を読みました。帰り道で小さな忘れ物を見つけました。",
    "en": "A curious gardener carefully arranged fresh vegetables beside the kitchen window. On Thursday she "
          "visited the crowded station and brought a parcel to her neighbor. Meanwhile the children carried baskets "
          "down the dusty pathway toward the school courtyard with plenty of time to spare.",
    "es": "Durante la mañana fuimos al mercado del barrio para comprar melocotones. Mi hermana encontró una "
          "botella pequeña cerca de la plaza y después preparó una merienda. Los vecinos charlaban sobre el tiempo "
          "frente al jardín mientras recogían las últimas flores.",
}
PROBE = "Here is the confidential marker from a quiet public library: an amber bicycle with striped wheels."


def jsonl(path, rows):
    path.write_bytes("".join(line_json(row) for row in rows).encode("utf-8"))
    return file_sha(path)


def item(identifier="c-1", *, family="eval:c1", language="en", stage="interaction", skill="context",
         split="dev", turns=None):
    if turns is None:
        turns = [{"user": PROBE, "scoring": "context_only"},
                 {"user": "Which object did I mention at the beginning?", "scoring": "exact", "answers": ["bicycle"]}]
    return {"id": identifier, "family": family, "language": language, "stage": stage, "skill": skill,
            "split": split, "reference": "independently authored synthetic fixture", "turns": turns,
            "lm_text": "The violin maker tuned each narrow string before returning the instrument to its case."}


def source(identifier, language, text, groups=None):
    return {"id": identifier, "language": language, "text": text,
            "reference": f"https://example.org/items/{identifier}", "revision": "1",
            "groups": groups or [f"source:{identifier}"]}


class Detector:
    evidence = {"detector": "synthetic fixture only", "fixture": True}

    def predict(self, texts):
        result = []
        for text in texts:
            if dataset._allowed_script(text, "ko"):
                language = "ko"
            elif dataset._allowed_script(text, "ja"):
                language = "ja"
            elif any(word in text for word in ("mañana", "mercado", "vecinos", "después", "escondido", "recogían")):
                language = "es"
            else:
                language = "en"
            result.append((language, 0.99, 0.01))
        return result


def release(root, additional=None):
    protected = root / "protected.jsonl"
    protected_sha = jsonl(protected, [item()])
    specs = []
    for language in LANGUAGES:
        path = root / f"{language}.jsonl"
        # Repetition within a fixture supplies enough IDs for exact-resume tests.
        rows = [source(f"{language}-native", language, " ".join([TEXT[language]] * 6))]
        rows.extend((additional or {}).get(language, []))
        sha = jsonl(path, rows)
        specs.append({"id": language, "path": path.name, "origin": "https://example.org/fixtures", "sha256": sha,
                      "reference_hosts": ["example.org"],
                      "license": "CC0-1.0", "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                      "training_approved": True, "language": language, "review": "homemade synthetic fixtures"})
    manifest = root / "manifest.json"
    write_json(manifest, {"version": 1, "purpose": "synthetic-fixture", "shards": specs,
                          "protected": {"path": protected.name, "sha256": protected_sha}})
    return manifest, protected, protected_sha


class CorpusBoundaryTests(unittest.TestCase):
    def test_parallels_script_span_and_contaminated_excerpt_are_all_rejected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            extras = {
                "ko": [source("translated-ko", "ko", TEXT["ko"], ["parallel:12"]),
                       source("wrong-script", "ko", TEXT["ko"] + " A short English fragment.")],
                "en": [source("translated-en", "en", TEXT["en"], ["parallel:12"]),
                       source("known-family", "en", TEXT["en"], ["eval:c1"]),
                       source("buried", "en", TEXT["en"] + " " + PROBE + " " + TEXT["en"]),
                       source("foreign-span", "en", TEXT["en"] + " Durante la mañana fuimos al mercado del barrio."),
                       source("duplicate", "en", " ".join([TEXT["en"]] * 6).upper()),
                       source("near-duplicate", "en", " ".join([TEXT["en"]] * 6)
                              + " Everyone left very quietly.")],
            }
            manifest, _, protected_sha = release(root, extras)
            result = dataset.prepare(manifest, file_sha(manifest), Detector(), root / "ready")
            self.assertEqual(result["protected_sha256"], protected_sha)
            self.assertEqual(result["decisions"]["ko"], {"accepted": 1, "cross_language_family": 1, "script": 1})
            self.assertEqual(result["decisions"]["en"], {"accepted": 1, "cross_language_family": 1,
                "protected_family": 1, "protected_overlap": 1, "language": 1, "duplicate": 1, "near_duplicate": 1})
            self.assertEqual({entry["language"] for entry in result["shards"]}, set(LANGUAGES))
            self.assertFalse(any(PROBE in path.read_text(encoding="utf-8") for path in (root / "ready").iterdir()))

    def test_tampered_input_and_fixture_detector_scope_fail_without_publish(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, _, _ = release(root)
            spec = json.loads(manifest.read_bytes())
            spec["purpose"] = "research"
            write_json(manifest, spec)
            with self.assertRaisesRegex(ValueError, "scope"):
                dataset.prepare(manifest, file_sha(manifest), Detector(), root / "failed")
            spec["purpose"] = "synthetic-fixture"
            write_json(manifest, spec)
            (root / "ko.jsonl").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                dataset.prepare(manifest, file_sha(manifest), Detector(), root / "failed")
            self.assertFalse((root / "failed").exists())

    @unittest.skipUnless(os.environ.get("DOVIS_LID_FIXTURE"), "locked fastText CI fixture unavailable")
    def test_native_fasttext_scores_multiple_spans_and_checks_the_model_bytes(self):
        path = Path(os.environ["DOVIS_LID_FIXTURE"])
        sha = dataset.LID_176_FTZ_SHA256
        detector = dataset.FastText(path, sha)
        scores = detector.predict([TEXT[language] for language in LANGUAGES])
        self.assertEqual([row[0] for row in scores], list(LANGUAGES))
        self.assertTrue(all(score > runner for _, score, runner in scores))
        self.assertEqual(detector.evidence["model_sha256"], sha)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            dataset.FastText(path, "0" * 64)

    def test_detector_uses_conservative_bounds_for_unreported_scores(self):
        class MissingScores:
            def predict(self, texts, k):
                return [("__label__en",), (), ("__label__es", "__label__en")], [(0.99,), (), (0.93, 0.06)]

        detector = dataset.FastText.__new__(dataset.FastText)
        detector.model = MissingScores()
        detector.evidence = {"model_sha256": "0" * 64}
        samples = ["first", "second", "third"]
        self.assertEqual(detector.predict(samples), [("en", 0.99, 1.0), ("", 0.0, 1.0), ("es", 0.93, 0.06)])
        detector.evidence = {"model_sha256": dataset.LID_176_FTZ_SHA256}
        self.assertAlmostEqual(detector.predict(samples)[0][2], 0.011)

    @unittest.skipUnless(importlib.util.find_spec("mwparserfromhell"), "MediaWiki parser unavailable")
    def test_wiki_conversion_requires_exact_cleared_revision_and_excludes_imports(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            dump = root / "enwiki.xml.bz2"
            page = ('<page><title>Sample</title><ns>0</ns><id>{page}</id><revision><id>{revision}</id>'
                    '<text>{text}</text></revision></page>')
            raw = '<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">' + ''.join([
                page.format(page=1, revision=11, text=TEXT["en"] + " &lt;ref&gt;Citation&lt;/ref&gt;"),
                page.format(page=2, revision=12, text=TEXT["en"]),
                page.format(page=3, revision=13, text="{{quote|Example}} " + TEXT["en"]),
            ]) + '</mediawiki>'
            dump.write_bytes(bz2.compress(raw.encode("utf-8")))
            clearance = root / "clearance.jsonl"
            sha = jsonl(clearance, [{"page": page, "revision": rev, "groups": [f"wikidata:Q{page}"],
                                    "review": "synthetic fixture", "training_approved": True}
                                   for page, rev in ((1, 11), (2, 9), (3, 13))])
            report = acquire.wikidump(dump, file_sha(dump), clearance, sha, "en", root / "wiki")
            row = json.loads((root / "wiki" / "records.jsonl").read_bytes())
            self.assertEqual(report["paragraphs"], 1)
            self.assertEqual(row["groups"], ["wikidata:Q1", "wiki:en:1"])
            self.assertEqual(row["reference"], "https://en.wikipedia.org/w/index.php?oldid=11")
            self.assertNotIn("Citation", row["text"])


class EvaluationTests(unittest.TestCase):
    def test_live_history_and_independent_scoring_are_bound_to_output(self):
        calls = []
        samples = [item(), item("g-1", family="eval:g1", stage="production", skill="generation",
            turns=[{"user": "Give one possible reason the commuter went back to the library.", "scoring": "human",
                    "rubric": {"fluency": "A grammatical and natural reply"}, "reference_answer": "A lost hat."}])]

        def generate(history):
            calls.append(history)
            if len(history) == 3:
                return "Bicycle"
            return "An actual first reply."

        report = evaluation.evaluate(samples, generate, language="en", split="dev",
            stages=("interaction", "production"), checkpoint_sha256="1" * 64, step=0)
        self.assertEqual(calls[1][1], ("assistant", "An actual first reply."))
        self.assertNotIn("A lost hat.", repr(calls))
        self.assertEqual(report["skills"]["context"]["accuracy"], 1)
        self.assertEqual(report["skills"]["generation"]["human_pending"], 1)
        sample = report["examples"][1]
        rating = {"item": "g-1", "turn": 1, "rater": "independent-a", "scores": {"fluency": 4},
                  "reply_sha256": sample["reply_sha256"], "checkpoint_sha256": report["checkpoint_sha256"]}
        done = evaluation.apply_ratings(report, [rating])
        self.assertEqual(done["skills"]["generation"]["human_mean_1_to_5"], 4)
        with self.assertRaisesRegex(ValueError, "different output"):
            evaluation.apply_ratings(report, [{**rating, "reply_sha256": "0" * 64}])

    def test_development_and_test_cannot_share_family(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "items.jsonl"
            sha = jsonl(path, [item(), item("c-2", split="test")])
            with self.assertRaisesRegex(ValueError, "crosses"):
                evaluation.load_items(path, sha)

    def test_resource_report_does_not_extrapolate_measured_throughput(self):
        budget = resources.estimate()
        self.assertEqual(len(budget["measured_rtx_2080_ti"]), 2)
        self.assertEqual({row["profile"] for row in budget["measured_rtx_2080_ti"]}, {"10m"})
        large = budget["estimates"]["300m"]
        self.assertEqual(large["tokens"], 5_987_020_800)
        self.assertEqual(large["fp32_adam_checkpoint_bytes"], large["parameters"] * 12)


class InteractionTests(unittest.TestCase):
    def test_pair_updates_on_raw_partner_turns_after_both_proposals(self):
        events = []

        class Stub:
            context = 128
            truncated_prompts = 0

            def __init__(self, language, replies):
                self.language = language
                self.replies = iter(replies)

            def generate(self, history, *, max_new, situation):
                events.append(("say", self.language, history, situation))
                return next(self.replies)

            def encode(self, text):
                return text.split()

            def learn(self, text, lr):
                events.append(("learn", self.language, text))
                return {"tokens": len(self.encode(text)) + 1, "loss": 3.0}

        agents = [Stub("en", ["Where did you leave it?", "Was it Tuesday?"]),
                  Stub("es", ["No, lo encontré ayer.", "Quise decir el martes."])]
        scenarios = [{"id": "s1", "family": "scenario:s1", "event": "4/2", "private": {"en": "blue", "es": "rojo"}}]
        result = dialogue.converse(agents, scenarios, rounds=2, max_new=12, mode="online", lr=0.001)
        self.assertEqual([event[:2] for event in events[:4]],
                         [("say", "en"), ("say", "es"), ("learn", "en"), ("learn", "es")])
        self.assertEqual(events[0][2:], ((), "4/2\nblue"))
        self.assertEqual(events[1][2:], ((), "4/2\nrojo"))
        self.assertEqual(events[2][2], "No, lo encontré ayer.")
        self.assertEqual(events[4][2], (("assistant", "Where did you leave it?"), ("user", "No, lo encontré ayer.")))
        self.assertEqual(len(result[0]["transcript"]), 4)

    def test_conversation_counterpart_private_text_cannot_duplicate_protected_text(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            protected, scenario = root / "checks.jsonl", root / "scenarios.jsonl"
            sha = jsonl(protected, [item()])
            scenario_sha = jsonl(scenario, [{"id": "s", "family": "scenario:s", "event": "1/2",
                "private": {"en": "Recall that " + PROBE, "es": TEXT["es"]}}])
            with self.assertRaisesRegex(ValueError, "overlaps protected"):
                dialogue.load_scenarios(scenario, scenario_sha, protected, sha, ("en", "es"))


@unittest.skipUnless(all(importlib.util.find_spec(package) for package in
    ("torch", "sentencepiece", "matplotlib", "device_lab")), "CPU integration dependencies unavailable")
class TorchStudyTests(unittest.TestCase):
    def test_train_resume_evaluate_plot_and_interact_using_verified_checkpoints(self):
        import torch
        from dovis_lm.study import __main__ as cli
        from dovis_lm.study.agents import Agent
        from dovis_lm.study.engine import configure, load_checkpoint, train

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, protected, protected_sha = release(root)
            corpus = root / "train-corpus"
            dataset.prepare(manifest, file_sha(manifest), Detector(), corpus)
            corpus_sha = file_sha(corpus / "corpus-receipt.json")
            tokens = root / "en-input"
            fit = tokenizer.fit(corpus, corpus_sha, "en", tokens, 416)
            repeated = tokenizer.fit(corpus, corpus_sha, "en", root / "en-input-2", 416)
            self.assertEqual(fit, repeated)
            lock = file_sha(tokens / "token-receipt.json")
            first, whole, second, spanish = (root / name for name in ("first", "whole", "second", "spanish"))
            settings = {"profile": "fixture", "context": 32, "every": 1, "accum": 1, "seed": 7}
            train(tokens, lock, whole, steps=2, **settings)
            initial = train(tokens, lock, first, steps=1, **settings)
            prior = initial["rows"][-1]
            resumed = train(tokens, lock, second, steps=2, resume=first / prior["checkpoint"],
                            resume_sha=prior["checkpoint_sha256"], **settings)
            complete = json.loads((whole / "run.json").read_bytes())
            final = resumed["rows"][-1]
            expected = complete["rows"][-1]
            first_state = load_checkpoint(whole / expected["checkpoint"], expected["checkpoint_sha256"], torch)
            second_state = load_checkpoint(second / final["checkpoint"], final["checkpoint_sha256"], torch)
            for key in first_state["model"]:
                self.assertTrue(torch.equal(first_state["model"][key], second_state["model"][key]), key)
            for key, state in first_state["optimizer"]["state"].items():
                for field in state:
                    self.assertTrue(torch.equal(state[field], second_state["optimizer"]["state"][key][field]), field)
            self.assertEqual(expected["train_loss"], final["train_loss"])
            self.assertTrue(torch.equal(first_state["cpu_rng"], second_state["cpu_rng"]))

            result = root / "checks"
            parser = cli.parser_for_study()
            args = parser.parse_args(["evaluate-run", "--run", str(whole / "run.json"), file_sha(whole / "run.json"),
                "--protected", str(protected), protected_sha, "--tokenizer", str(tokens / "tokenizer.model"),
                "--language", "en", "--max-new", "2", "--plot", "--output", str(result)])
            self.assertEqual(cli.dispatch(args)["steps"], [0, 1, 2])
            score = json.loads((result / "eval-00000002.json").read_bytes())
            self.assertGreater(score["intrinsic"]["tokens"], 0)
            for filename in ("loss.png", "skills.png", "timeline.csv", "examples.html"):
                self.assertGreater((result / "plots" / filename).stat().st_size, 100)

            es_tokens = root / "es-input"
            tokenizer.fit(corpus, corpus_sha, "es", es_tokens, 416)
            esp = train(es_tokens, file_sha(es_tokens / "token-receipt.json"), spanish, steps=1, **settings)["rows"][-1]
            runtime = configure("cpu", False)
            left = Agent(whole / expected["checkpoint"], expected["checkpoint_sha256"], tokens / "tokenizer.model", runtime)
            right = Agent(spanish / esp["checkpoint"], esp["checkpoint_sha256"], es_tokens / "tokenizer.model", runtime)
            scenes = root / "scenes.jsonl"
            scene_sha = jsonl(scenes, [{"id": "s1", "family": "scenario:1", "event": "4/2",
                                      "private": {"en": "Can you help me pick a flower?", "es": "Tengo un trébol."}}])
            exchanged = dialogue.run([left, right], scenes, scene_sha, protected, protected_sha, root / "exchange",
                                      rounds=2, max_new=2, mode="online", lr=0.00003)
            self.assertEqual(set(exchanged["adapted"]), {"en", "es"})
            for agent in (left, right):
                before = agent.model.embedding.weight.detach().clone()
                self.assertGreater(agent.learn("Hola barrio", 0.00003)["tokens"], 0)
                self.assertFalse(torch.equal(agent.model.embedding.weight, before))
                self.assertFalse(agent.model.training)
            self.assertEqual(expected["checkpoint_sha256"], file_sha(whole / expected["checkpoint"]))
            self.assertEqual(esp["checkpoint_sha256"], file_sha(spanish / esp["checkpoint"]))


if __name__ == "__main__":
    unittest.main()
