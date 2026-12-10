from contextlib import closing
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alphapulse.doctor import doctor
from alphapulse.events import parse_sec_filings, scheduled_earnings
from alphapulse.learning_readiness import learning_readiness
from alphapulse.stage5 import (
    BriefContent, BriefEvidence, EventBrief, configured_brief_provider, freeze_evidence, generate_event_brief,
    load_master_dictionary, score_evidence, score_text,
)
from alphapulse.stage5_experiments import LexiconRow, _run_contract, lexicon_features
from alphapulse.replay_events import HISTORICAL_SEC
from alphapulse.replay_store import freeze_backfill, replay_experiment_summary, save_replay_experiment
from alphapulse.storage import ForecastStore


CUTOFF = "2026-12-04T21:45:13Z"
FIXTURE = tuple(BriefEvidence(**row) for row in json.loads(
    (ROOT / "tests/fixtures/nvda-dec-03-04-event-brief.json").read_text(encoding="utf-8-sig")))


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns


class LexiconAndBriefTests(unittest.TestCase):
    def test_counts_normalize_by_token_and_handle_empty_text(self):
        score = score_text("UNCERTAIN—uncertain lawsuit; delay limits covenant")
        self.assertEqual(score.token_count, 6)
        self.assertEqual(score.counts, {"uncertainty": 2, "litigious": 1, "negative": 1, "constraining": 1})
        self.assertAlmostEqual(score.densities["uncertainty"], 1 / 3)
        self.assertTrue(score.uncertainty_flag)
        self.assertEqual(score_text("").token_count, 0)
        self.assertEqual(set(score_text("123 !").densities.values()), {0.0})
        self.assertFalse(score_text("123 !").uncertainty_flag)

    def test_optional_master_dictionary_adds_only_active_categories(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "dictionary.csv"
            path.write_text("Word,Uncertainty,Litigious,Negative,Constraining\n"
                            "FOOBAR,2009,0,-2020,2026\n", encoding="utf-8")
            score = score_text("foobar uncertain", load_master_dictionary(path))
            self.assertEqual(score.counts, {"uncertainty": 2, "litigious": 0, "negative": 0, "constraining": 1})

    def test_nvda_frozen_boundary_and_exact_filing(self):
        for cutoff, visible, event, primary in (
            ("2026-12-03T16:05:00-05:00", {"hearing"}, "regulatory", "hearing"),
            ("2026-12-04T10:34:59-05:00", {"hearing"}, "regulatory", "hearing"),
            ("2026-12-04T10:35:00-05:00", {"hearing", "media-delay"}, "filing_delay", "media-delay"),
            ("2026-12-04T16:45:12-05:00", {"hearing", "media-delay"}, "filing_delay", "media-delay"),
            ("2026-12-04T16:45:13-05:00", {item.evidence_id for item in FIXTURE}, "filing_delay", FIXTURE[-1].evidence_id),
        ):
            with self.subTest(cutoff=cutoff):
                self.assertEqual({item.evidence_id for item in freeze_evidence(FIXTURE, cutoff)}, visible)
                brief = generate_event_brief(FIXTURE, cutoff)
                self.assertEqual(brief.source_mode, "deterministic")
                self.assertEqual((brief.event_type, brief.cited_ids), (event, [primary]))
                self.assertLessEqual(len(brief.plain_english_summary.split()), 45)
                self.assertEqual(score_evidence(FIXTURE, cutoff), score_evidence(
                    [item for item in FIXTURE if item.evidence_id in visible], cutoff))
                if event == "filing_delay":
                    self.assertEqual(brief.uncertainty_level, "high")
        official = generate_event_brief(FIXTURE, CUTOFF)
        self.assertEqual(official.novelty, "follow_up")
        self.assertIn("formal notice", official.plain_english_summary)

    def test_rules_cover_sec_items_schedule_and_news_freshness(self):
        evidence = (replace(FIXTURE[-1], form_type="8-K", items=("2.02",)),)
        self.assertEqual(generate_event_brief(evidence, CUTOFF).event_type, "earnings")
        changed = (replace(evidence[0], items=("5.02",)),)
        self.assertEqual(generate_event_brief(changed, CUTOFF).event_type, "executive_change")
        announced = datetime.fromisoformat("2026-12-05T12:00Z")
        date = datetime.fromisoformat("2026-12-10T12:00Z").date()
        schedule = (BriefEvidence.event(scheduled_earnings("NVDA", date, date, announced)),)
        self.assertEqual(generate_event_brief(schedule, CUTOFF).event_type, "none")
        self.assertEqual(generate_event_brief(schedule, "2026-12-05T12:00Z").novelty, "scheduled_only")
        self.assertEqual(generate_event_brief((replace(FIXTURE[0], freshness_tag="partially_priced_in"),),
                                              CUTOFF).novelty, "follow_up")

    def test_cloud_schema_and_evidence_checks(self):
        reply = dict(event_type="regulatory", novelty="new_catalyst", uncertainty_level="medium",
                     direction_hint="neutral", plain_english_summary="A hearing could lead to wider price swings.",
                     cited_ids=["hearing"])
        generate = Mock(return_value=(json.dumps(reply), "test-model-2026-12-01"))
        early = "2026-12-03T16:05:00-05:00"
        brief = generate_event_brief(reversed(FIXTURE), early, cloud=generate)
        self.assertEqual((brief.source_mode, brief.model_version), ("cloud", "test-model-2026-12-01"))
        prompt = generate.call_args.args[0]
        self.assertIn("hearing", prompt)
        self.assertNotIn("media-delay", prompt)
        self.assertNotIn(FIXTURE[-1].evidence_id, prompt)
        generate.return_value = (json.dumps({**reply, "cited_ids": ["media-delay"]}), "test-model")
        with self.assertRaisesRegex(ValueError, "frozen evidence"):
            generate_event_brief(FIXTURE, early, cloud=generate)
        for changes in ({"cited_ids": []}, {"cited_ids": ["hearing", "hearing"]}, {"plain_english_summary": "a " * 46},
                        {"uncertainty_level": "critical"}, {"extra": True}):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                BriefContent.model_validate({**reply, **changes})
        with self.assertRaises(ValidationError):
            EventBrief(**reply, source_mode="cloud")
        generate.reset_mock()
        no_event = generate_event_brief([], CUTOFF, cloud=generate)
        self.assertEqual((no_event.event_type, no_event.cited_ids), ("none", []))
        generate.assert_not_called()

    def test_provider_adapters_preserve_reported_model_versions(self):
        content = BriefContent.model_validate({"event_type": "regulatory", "novelty": "new_catalyst",
                                               "uncertainty_level": "medium", "direction_hint": "neutral",
                                               "plain_english_summary": "The hearing may widen price moves.",
                                               "cited_ids": ["hearing"]})
        for provider, name, settings, response in (
            ("gemini", "google.genai.Client", {"GEMINI_API_KEY": "fake", "ALPHAPULSE_GEMINI_MODEL": "alias"},
             Mock(text=content.model_dump_json(), model_version="gemini-version-001")),
            ("openai", "openai.OpenAI", {"OPENAI_API_KEY": "fake", "ALPHAPULSE_OPENAI_MODEL": "alias"},
             Mock(output_parsed=content, model="openai-version-001")),
        ):
            with self.subTest(provider=provider), patch(name) as constructor, patch.dict(os.environ, settings):
                client = constructor.return_value.__enter__.return_value
                service = client.models.generate_content if provider == "gemini" else client.responses.parse
                service.return_value = response
                with configured_brief_provider(provider) as cloud:
                    brief = generate_event_brief(FIXTURE[:1], CUTOFF, cloud=cloud)
                self.assertEqual(brief.model_version, f"{provider}-version-001")
                self.assertEqual(service.call_args.kwargs["model"], "alias")

    def test_persistence_is_additive_and_cutoff_gates_reads(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "live.db"
            store = ForecastStore(path)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("DROP TABLE event_briefs")
            now = datetime.fromisoformat(CUTOFF)
            original = learning_readiness(path, as_of_utc=now)
            store = ForecastStore(path)
            brief = generate_event_brief(FIXTURE, CUTOFF)
            generated = "2026-12-04T21:45:14Z"
            store.save_event_brief("NVDA", CUTOFF, generated, brief, FIXTURE)
            self.assertIsNone(store.latest_event_brief("NVDA", CUTOFF))
            saved = store.latest_event_brief("NVDA", generated)
            self.assertEqual(saved["cited_ids"], brief.cited_ids)
            self.assertEqual(saved["citations"][0]["url"], FIXTURE[-1].url)
            self.assertEqual(learning_readiness(path, as_of_utc=now), original)


class ReplayAndDoctorTests(unittest.TestCase):
    def test_lexicon_only_consumes_visible_exact_sec_records(self):
        late, date_only = parse_sec_filings("NVDA", 1045810, {
            "form": ["NT 10-Q", "8-K"], "accessionNumber": ["0001045810-26-000095", "0001045810-26-000096"],
            "filingDate": ["2026-12-04"] * 2, "acceptanceDateTime": [CUTOFF, ""],
            "primaryDocDescription": ["uncertain delay lawsuit", "loss default"]},
            datetime.fromisoformat("2026-12-06T14:00Z"))
        records = [(late, HISTORICAL_SEC), (date_only, HISTORICAL_SEC)]
        args = ("NVDA", "2026-12-04T21:45:12Z", "2026-12-01T00:00Z")
        self.assertEqual(lexicon_features(records, *args), ((0.0, 0.0, 0.0), False))
        features, available = lexicon_features(records, "NVDA", CUTOFF, args[-1])
        self.assertTrue(available)
        self.assertTrue(all(feature > 0 for feature in features))
        self.assertEqual(lexicon_features(records, "NVDA", "2026-12-05T16:00Z", args[-1]),
                         (features, available))
        self.assertEqual(lexicon_features([(late, "live_capture")], "NVDA", CUTOFF, args[-1]),
                         ((0.0, 0.0, 0.0), False))

    def test_fold_predictions_are_deterministic_and_ignore_evaluation_labels(self):
        dates = [f"2026-12-{i:02d}" for i in range(1, 10)]
        index = {}
        for i, day in enumerate(dates):
            time = f"{day}T21:05:00Z"
            row = LexiconRow(datetime.fromisoformat(day).date(), "NVDA", (-1) ** i * (i + 0.3), "UP",
                             (), (), (i + 1,) * 6, 1.0, False, (i % 2, 0, 0), bool(i % 2),
                             (i / 10, 0.0, 0.0), True)
            index[day, "NVDA"] = (row, {"label_available_at_utc": time, "due_at_utc": time, "evidence_cutoff_utc": time})
        validation = {"train_due_et_dates": dates[:3], "evaluation_due_et_dates": dates[3:5],
                      "split_cutoff_utc": f"{dates[3]}T21:05:00Z"}
        locked = {"train_due_et_dates": dates[:5], "evaluation_due_et_dates": dates[5:],
                  "split_cutoff_utc": f"{dates[5]}T21:05:00Z"}
        folds = {"validation": [validation], "locked_test": locked}
        first, (_, predictions) = _run_contract(index, folds, ["NVDA"])
        second, _ = _run_contract(index, folds, ["NVDA"])
        self.assertEqual(first, second)
        for day in dates[5:]:
            row, contract = index[day, "NVDA"]
            index[day, "NVDA"] = (replace(row, observed=999), contract)
        _, (_, changed) = _run_contract(index, folds, ["NVDA"])
        for name in predictions:
            np.testing.assert_array_equal(predictions[name], changed[name])
        bad = {"validation": [validation], "locked_test": {**locked, "split_cutoff_utc": f"{dates[0]}T21:05:00Z"}}
        with self.assertRaisesRegex(ValueError, "unavailable training label"):
            _run_contract(index, bad, ["NVDA"])

    def test_stage_summaries_are_disjoint_and_idempotent(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "replay.db"
            run = freeze_backfill(path, [], [], None, {"symbols": [], "target_symbols": [],
                                  "as_of_utc": CUTOFF, "intraday_variance_multipliers": [1.5, 1.2]})
            for stage in ("stage3", "stage4", "stage5"):
                manifest = {"experiment_id": stage + "-fixture", "replay_run_id": run["run_id"],
                            "contracts_and_folds_sha256": run["contracts_and_folds_sha256"]}
                save_replay_experiment(path, manifest)
            before = fingerprint(path)
            save_replay_experiment(path, manifest)
            for stage in ("stage3", "stage4", "stage5"):
                self.assertEqual(replay_experiment_summary(path, stage)["experiment_id"], stage + "-fixture")
            self.assertEqual(fingerprint(path), before)

    def test_doctor_missing_and_corrupt_inputs_without_environment_values(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            db, replay, config = (root / name for name in ("missing.db", "replay.db", "bad.json"))
            config.write_text("invalid JSON")
            replay.write_bytes(b"bad SQLite file")
            replay_before = fingerprint(replay)
            secret = "SANDBOX_DOCTOR_SECRET"
            email = "SANDBOX_DOCTOR@example.test"
            (root / ".env").write_text(f'GEMINI_API_KEY={secret}\nALPHAPULSE_SEC_USER_AGENT="Example {email}"')
            with patch.dict(os.environ, {}, clear=True), patch("alphapulse.doctor.WindowsStartup") as startup:
                startup.return_value.status.return_value = dict(available=True, enabled=False, conflict=True)
                result = doctor(root, db, replay, config)
            self.assertEqual(result["observation_db"]["status"], "missing")
            self.assertEqual(result["replay_db"]["status"], "unreadable")
            self.assertEqual(result["windows_startup"]["conflict"], True)
            self.assertFalse(result["watchlist"]["valid"])
            self.assertEqual(result["environment"]["GEMINI_API_KEY"], {"configured": True})
            self.assertEqual(result["environment"]["ALPHAPULSE_SEC_USER_AGENT"], {"configured": True})
            self.assertNotIn(secret, json.dumps(result))
            self.assertNotIn(email, json.dumps(result))
            self.assertFalse(db.exists())
            self.assertEqual(fingerprint(replay), replay_before)

    def test_doctor_cli_leaves_an_existing_observation_file_untouched(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            db, replay = root / "test.db", root / "missing.db"
            ForecastStore(db).protect_dataset(sample=False)
            before = fingerprint(db)
            secret = "DOCTOR_SUBPROCESS_FIXTURE_SECRET"
            result = subprocess.run([sys.executable, str(ROOT / "run.py"), "--doctor", "--db", str(db),
                                     "--replay-db", str(replay)], cwd=root, check=True, capture_output=True, text=True,
                                    env={**os.environ, "OPENAI_API_KEY": secret, "ALPHAPULSE_OPENAI_MODEL": secret})
            report = json.loads(result.stdout)
            self.assertTrue(report["paper_trading_only"])
            self.assertEqual(report["observation_db"]["forward_post_close"]["settled_days"], 0)
            self.assertEqual(report["observation_db"]["forward_post_close"]["checkpoint_days"], 40)
            self.assertNotIn(secret, result.stdout + result.stderr)
            self.assertFalse(replay.exists())
            self.assertEqual(fingerprint(db), before)
