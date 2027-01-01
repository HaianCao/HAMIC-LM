"""Word-level PhoNER predictions are scored on the original syllable gold."""

from hamic.downstream import TaskData, TaskSpec
from hamic.downstream.words import Segmentation, expand_word_tags, segment_task, syllable_key


def test_phoner_word_rows_keep_syllable_gold():
    tokens = ["Bệnh", "viện", "Bạch", "Mai", "tiếp", "nhận"]
    tags = ["O", "O", "B-ORGANIZATION", "I-ORGANIZATION", "O", "O"]
    key = syllable_key(tokens)
    seg = Segmentation(groups={key: [2, 2, 2]})
    spec = TaskSpec("phoner", "token", "phoner", "local", metric="entity_f1")
    out = segment_task(TaskData(spec, {"test": [{"tokens": tokens, "tags": tags}]}, []), seg)
    row = out.splits["test"][0]
    assert row["tokens"] == ["Bệnh_viện", "Bạch_Mai", "tiếp_nhận"]
    assert row["tags"] == ["O", "B-ORGANIZATION", "O"]
    assert row["syllable_tags"] == tags
    assert row["word_sizes"] == [2, 2, 2]
    # Word predictions expand back onto the syllables the gold is written on.
    assert expand_word_tags(row["tags"], row["word_sizes"]) == tags
    assert expand_word_tags(["I-LOC", "O"], [2, 1, 3]) == ["I-LOC", "I-LOC", "O"]
