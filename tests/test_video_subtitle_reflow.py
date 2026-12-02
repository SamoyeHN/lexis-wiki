"""Regression tests for VideoService.reflow_transcript_lines."""

from librarian.video import VideoService


def test_unpunctuated_auto_captions_do_not_collapse():
    """Unpunctuated YouTube auto-captions must stay split into multiple timestamped chunks."""
    lines = [
        "[00:01.00] [Music] I guess we all believe that time is pretty constant",
        "[00:04.50] but around the world attitudes to it differ greatly",
        "[00:08.20] while you can set your watch by Swiss trains not all cultures",
        "[00:12.00] break the day down into minutes and seconds for other cultures",
        "[00:16.10] punctuality is a very different matter a German sales executive",
        "[00:21.00] trying to open doors in a number of African countries",
        "[00:25.40] scheduled two meetings a day for him quite easy going",
        "[00:30.20] his first meeting did not even take place till a day later",
        "[00:38.50] by the end of his trip he was so stressed out he could hardly operate",
        "[00:44.00] [Music] in Africa like in the Middle East or South America",
        "[00:49.00] they work in blocks of time half a day maybe",
        "[00:54.00] certainly not in minutes",
    ]
    res = VideoService.reflow_transcript_lines(lines)
    assert len(res) >= 4
    assert res[0].startswith("[00:01.00]")
    assert any(line.startswith("[00:44.00] [Music]") for line in res)
    orig_words = " ".join(line.split("] ", 1)[1] for line in lines).split()
    out_words = " ".join(line.split("] ", 1)[1] for line in res).split()
    assert out_words == orig_words


def test_punctuated_captions_reflow_at_sentence_boundaries():
    """Punctuated multi-line captions still merge and split cleanly at sentence boundaries."""
    lines = [
        "[00:01.00] I guess we all believe",
        "[00:02.50] that time is constant. Around the world",
        "[00:05.00] attitudes differ greatly.",
    ]
    res = VideoService.reflow_transcript_lines(lines)
    assert len(res) == 2
    assert res[0] == "[00:01.00] I guess we all believe that time is constant."
    assert res[1].startswith("[00:04.")
    assert res[1].endswith("Around the world attitudes differ greatly.")


def test_already_sentence_aligned_triggers_idempotency_guard():
    """Already sentence-aligned Whisper lines must pass through untouched."""
    lines = [
        "[00:01.20] First complete sentence.",
        "[00:05.40] Second complete sentence!",
        "[00:09.80] Third complete sentence?",
    ]
    res = VideoService.reflow_transcript_lines(lines)
    assert res == lines
