from macronized_endings import tag_to_endings


def test_every_tag_of_the_lexicon_has_nine_characters():
    tags_of_another_length = [tag for tag in tag_to_endings if len(tag) != 9]

    assert tag_to_endings
    assert tags_of_another_length == []
