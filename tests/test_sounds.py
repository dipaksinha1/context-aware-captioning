"""Sound cue logic with scripted classifier scores; model quality is checked in VALIDATION.md."""
import json
import unittest

import numpy as np

from context_caption.captions import apply_sound_edits
from context_caption.evaluate import evaluate, sound_cues
from context_caption.exporters import to_json, to_srt, to_vtt
from context_caption.player import player_html
from context_caption.schema import Caption, Project, SoundEvent
from context_caption.sounds import cue_text, detect_sound_events, merge_events, windows


def project(events=(), captions=None):
    captions = captions if captions is not None else [
        Caption(1, 1.0, 2.5, "A", "Hello there", "Hello there")]
    return Project(captions, speakers={"A": "Ana"}, sound_events=list(events))


class MergeTests(unittest.TestCase):
    def test_windows_cover_recording(self):
        self.assertEqual(windows(5.5, 3.0, 1.0), [0.0, 1.0, 2.0, 2.5])
        self.assertEqual(windows(2.0, 3.0, 1.0), [0.0])
        self.assertEqual(windows(0, 3.0, 1.0), [])

    def test_runs_become_events_on_central_spans(self):
        starts = [0.0, 1.0, 2.0, 3.0, 4.0]
        scores = [{}, {"Laughter": .8}, {"Laughter": .6}, {}, {}]
        [event] = merge_events(starts, scores, 7.0, window=3.0, hop=1.0)
        # Window 1 covers 1-4 s; its central second is 2-3 s. Window 2 extends the run to 4 s.
        self.assertEqual((event.start, event.end, event.label, event.score), (2.0, 4.0, "laughter", .8))

    def test_first_and_last_windows_reach_the_edges(self):
        events = merge_events([0.0, 1.0], [{"Applause": .9}, {"Applause": .9}], 4.0, 3.0, 1.0)
        self.assertEqual((events[0].start, events[0].end), (0.0, 4.0))

    def test_labels_sharing_a_cue_combine_as_noisy_or(self):
        # 0.2 alone is below the 0.25 threshold; chuckle 0.2 and laughter 0.2 give 0.36.
        self.assertEqual(merge_events([0.0], [{"Laughter": .2}], 3.0), [])
        [event] = merge_events([0.0], [{"Laughter": .2, "Chuckle, chortle": .2}], 3.0)
        self.assertEqual((event.label, event.score), ("laughter", .36))

    def test_speech_labels_are_ignored_and_music_needs_more_evidence(self):
        self.assertEqual(merge_events([0.0], [{"Speech": .99, "Music": .45}], 3.0), [])
        [event] = merge_events([0.0], [{"Music": .55}], 3.0)
        self.assertEqual(event.label, "music")

    def test_simultaneous_cues_are_kept(self):
        events = merge_events([0.0], [{"Music": .8, "Applause": .6}], 3.0)
        self.assertEqual({e.label for e in events}, {"music", "applause"})

    def test_ringing_reports_one_cue(self):
        [event] = merge_events([0.0, 1.0], [{"Alarm clock": .5, "Telephone bell ringing": .6},
                                            {"Alarm clock": .7}], 4.0, 3.0, 1.0)
        # Window 0 reports phone ringing, window 1 alarm; touching events from one group merge
        # under the stronger label.
        self.assertEqual((event.label, event.start, event.end, event.score), ("alarm", 0.0, 4.0, .7))

    def test_detect_uses_windows_of_the_recording(self):
        seen = []

        def classify(clips):
            seen.extend(len(c) for c in clips)
            return [{"Knock": .9} if i == 2 else {} for i in range(len(clips))]

        events = detect_sound_events(np.zeros(16000 * 6, np.float32), 16000, classify)
        self.assertEqual(seen, [48000] * 4)
        self.assertEqual([(e.start, e.end, e.label) for e in events], [(3.0, 4.0, "knocking")])
        with self.assertRaises(ValueError):
            detect_sound_events(np.zeros(100, np.float32), 8000, classify)


class OutputTests(unittest.TestCase):
    def test_cue_text_convention(self):
        self.assertEqual(cue_text("music"), "♪ music ♪")
        self.assertEqual(cue_text("laughter"), "[laughter]")

    def test_event_validation(self):
        with self.assertRaises(ValueError):
            SoundEvent(2.0, 1.0, "laughter")
        with self.assertRaises(ValueError):
            SoundEvent(0.0, 1.0, "   ")
        self.assertEqual(SoundEvent(0, 1, " dog   barking ").label, "dog barking")

    def test_json_round_trip_and_older_projects(self):
        original = project([SoundEvent(0.0, 1.0, "music", .7)])
        reopened = Project.from_dict(json.loads(to_json(original)))
        self.assertEqual(reopened.sound_events, original.sound_events)
        old = original.to_dict()
        del old["sound_events"]
        self.assertEqual(Project.from_dict(old).sound_events, [])

    def test_srt_interleaves_sound_cues_by_time(self):
        srt = to_srt(project([SoundEvent(0.0, 1.0, "music"), SoundEvent(2.0, 3.0, "laughter")]))
        self.assertEqual(srt.split("\n\n")[0], "1\n00:00:00,000 --> 00:00:01,000\n♪ music ♪")
        self.assertIn("2\n00:00:01,000 --> 00:00:02,500\nAna: Hello there", srt)
        self.assertIn("3\n00:00:02,000 --> 00:00:03,000\n[laughter]", srt)
        self.assertNotIn("laughter", to_srt(project([SoundEvent(2.0, 3.0, "laughter")]), sounds=False))

    def test_vtt_marks_sound_cues(self):
        vtt = to_vtt(project([SoundEvent(2.0, 3.0, "door <slam>")]))
        self.assertIn("::cue(.sound) { font-style: italic; }", vtt)
        self.assertIn("<c.sound>[door &lt;slam&gt;]</c>", vtt)

    def test_player_payload_and_toggle(self):
        p = project([SoundEvent(2.0, 3.0, "laughter")])
        self.assertIn('"text": "[laughter]"', player_html(b"x", "video/mp4", p))
        self.assertIn('"sounds": []', player_html(b"x", "video/mp4", p, sounds=False))
        # Labels are data, never markup.
        hostile = player_html(b"x", "audio/wav", project([SoundEvent(2, 3, "</script><b>")]))
        self.assertNotIn("</script><b>", hostile)


class EditTests(unittest.TestCase):
    def test_edit_delete_add_keeps_scores_only_for_unchanged_cues(self):
        p = project([SoundEvent(0, 1, "music", .7), SoundEvent(5, 6, "dog barking", .4),
                     SoundEvent(8, 9, "cough", .3)])
        rows = [{"start": 0.0, "end": 1.0, "label": "music", "score": .7},       # unchanged
                {"start": 5.0, "end": 6.0, "label": "door slams", "score": .4},  # relabelled
                {"start": 2.0, "end": 3.0, "label": "laughter", "score": None},  # added
                {"start": None, "end": float("nan"), "label": None}]             # blank new row
        edited = apply_sound_edits(p, rows)
        self.assertEqual([(e.start, e.label, e.score) for e in edited.sound_events],
                         [(0.0, "music", .7), (2.0, "laughter", None), (5.0, "door slams", None)])
        self.assertEqual(len(p.sound_events), 3)  # the original project is untouched

    def test_invalid_rows_change_nothing(self):
        p = project([SoundEvent(0, 1, "music")])
        for row in ({"start": 3.0, "end": 2.0, "label": "x"}, {"start": 1.0, "end": 2.0, "label": ""},
                    {"start": 1.0, "end": None, "label": "laughter"}):
            with self.assertRaises(ValueError):
                apply_sound_edits(p, [row])
        self.assertEqual(p.sound_events, [SoundEvent(0, 1, "music")])


class ScoreTests(unittest.TestCase):
    def test_recall_precision_with_tolerance(self):
        ref = project([SoundEvent(10, 12, "laughter"), SoundEvent(20, 21, "dog barking"),
                       SoundEvent(30, 35, "alarm")])
        hyp = project([SoundEvent(12.5, 13, "laughter"), SoundEvent(30, 31, "phone ringing"),
                       SoundEvent(50, 52, "music")])
        result = sound_cues(ref, hyp, tolerance=1.0)
        self.assertAlmostEqual(result["recall"], 1 / 3)
        self.assertAlmostEqual(result["precision"], 1 / 3)
        self.assertAlmostEqual(result["located_any_label"], 2 / 3)
        self.assertEqual(result["missed"], ["dog barking@20", "alarm@30"])
        self.assertEqual(result["false_alarms"], ["phone ringing@30", "music@50"])
        self.assertEqual(sound_cues(ref, hyp, tolerance=0)["recall"], 0)

    def test_evaluate_reports_sounds_only_when_present(self):
        self.assertNotIn("sounds", evaluate(project(), project()))
        result = evaluate(project([SoundEvent(0, 1, "music")]), project())
        self.assertEqual((result["sounds"]["recall"], result["sounds"]["precision"]), (0, None))


if __name__ == "__main__":
    unittest.main()
