"""Tests for finding names by their letters (``ontology/letters.py``)."""

from semantic_agent.ontology.letters import LetterIndex, threes_of


def test_a_name_is_cut_into_every_three_letters_with_a_space_at_each_end() -> None:
    assert threes_of("wreck") == {" wr", "wre", "rec", "eck", "ck "}


def test_capitals_underscores_and_signs_make_no_difference() -> None:
    assert threes_of("Upper_Lip") == threes_of("upper lip") == threes_of(" Upper-Lip. ")


def test_a_name_without_letters_has_no_threes_and_is_found_by_nothing() -> None:
    assert threes_of("—") == frozenset()

    index = LetterIndex({"sign": ["—"], "word": ["dash"]})

    assert index.search(["—"], 10) == []
    assert [found.id for found in index.search(["dash"], 10)] == ["word"]


def test_names_that_share_no_word_are_found_and_the_most_alike_comes_first() -> None:
    index = LetterIndex({"b1": ["wreck"], "b2": ["Submycenaean"], "b3": ["Subneolithic"]})

    found = index.search(["Submycenean"], 10)

    assert [alike.id for alike in found] == ["b2", "b3"]
    assert 0.5 < found[0].score < 1
    assert [alike.id for alike in index.search(["Wrack"], 10)] == ["b1"]


def test_the_same_letters_score_one() -> None:
    index = LetterIndex({"b1": ["Bronze Age"], "b2": ["Iron Age"]})

    (best, other) = index.search(["bronze_age"], 10)

    assert (best.id, best.score) == ("b1", 1.0)
    assert other.score < 1.0


def test_a_thing_counts_with_its_best_name_and_says_which_it_was() -> None:
    index = LetterIndex({"b1": ["Chalcolithic", "Copper Age"]})

    (found,) = index.search(["Prehistory", "Copper age"], 10)

    assert (found.name, found.asked, found.score) == ("Copper Age", "Copper age", 1.0)


def test_a_rare_three_weighs_more_than_a_common_one() -> None:
    # " age" is in every name, "jomon" in one. What shares the rare part is nearer.
    index = LetterIndex(
        {"common": ["Stone Age"], "rare": ["Jomon period"], "x": ["Ice Age"], "y": ["New Age"]}
    )

    assert index.search(["Jomon Age"], 1)[0].id == "rare"


def test_equally_alike_things_come_in_the_order_of_their_ids_and_the_limit_holds() -> None:
    index = LetterIndex({id_: ["Period"] for id_ in ("c", "a", "b")})

    assert [found.id for found in index.search(["Period"], 10)] == ["a", "b", "c"]
    assert [found.id for found in index.search(["Period"], 2)] == ["a", "b"]
